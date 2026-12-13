#!/usr/bin/env python3
"""
8-core parallel forensic goldmine scanner for enwik9 + cmix-neif-2.0 501 MB stream.

Produces exact, zero-guesswork rankings for Pillar 2 (Reversible Transforms & Metadata):
  1. Exact doc/stream_rate.tsv zone & top-hotspot breakdown (all 1,000 windows = 85.42 MB).
  2. Exact field-by-field byte & entropy anatomy of the 4.01 MB Metadata Block (1,151 KB coded,
     peaking at 3.6813 bpb in Window 2) across all 243,425 Part A and Part B lines.
  3. Full 1 GB enwik9 (all 243,425 articles, 8-core parallel) bot/template cluster discovery:
     - Known high-redundancy classes (US Census calibration, French communes, European/world
       municipalities, Calendar/Years/Days, Minor planets/Asteroids/NGC, Taxoboxes/Species,
       US Counties/Airports/Highways, Disambiguations, Lists, Redirects, Infoboxes, Wikitables)
     - Auto-discovered top-30 recurring boilerplate openings across all 243,425 articles
     - Exact raw MB, estimated stream MB, estimated reversible KB saved, and CPU hours recovered!
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import lzma
import math
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple


REF_PAGES = 243425
REF_STREAM_SIZE = 501062281


def load_stream_rate(repo_root: Path) -> List[dict]:
    rows = []
    tsv = repo_root / "doc" / "stream_rate.tsv"
    idx = 0
    with open(tsv, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#") or ln.startswith("from_byte"):
                continue
            p = ln.split("\t")
            idx += 1
            rows.append(
                {
                    "idx": idx,
                    "from": int(p[0]),
                    "to": int(p[1]),
                    "coded_b": int(p[2]),
                    "bpb": float(p[3]),
                }
            )
    return rows


def analyze_stream_rate(rows: List[dict]) -> dict:
    zones = [
        ("Metadata block (0..4.01M)", 0, 4008560),
        ("Census metadata (4.01..13.53M)", 4008560, 13528890),
        ("Text start + Redirs (13.53..23.05M)", 13528890, 23049220),
        ("Main articles P1 (23.05..294.13M)", 23049220, 294128090),
        ("Calendar block (294.13..304.15M)", 294128090, 304149490),
        ("Main articles P2 (304.15..479.02M)", 304149490, 479022920),
        ("Census stubs (479.02..501.06M)", 479022920, 501062281),
    ]
    z_out = []
    total_coded = sum(r["coded_b"] for r in rows)
    for name, lo, hi in zones:
        sub = [r for r in rows if r["from"] >= lo and r["to"] <= hi]
        raw = sum(r["to"] - r["from"] for r in sub)
        coded = sum(r["coded_b"] for r in sub)
        peak = max((r["bpb"] for r in sub), default=0.0)
        z_out.append(
            {
                "zone": name,
                "windows": len(sub),
                "raw_mb": round(raw / 1e6, 3),
                "coded_mb": round(coded / 1e6, 3),
                "pct_of_payload": round(100.0 * coded / total_coded, 2),
                "avg_bpb": round(8.0 * coded / raw, 4) if raw else 0.0,
                "peak_bpb": round(peak, 4),
            }
        )
    top_windows = sorted(rows, key=lambda r: r["coded_b"], reverse=True)[:25]
    return {"total_coded_b": total_coded, "zones": z_out, "top25_windows": top_windows}


def _shannon_bits(data: bytes) -> float:
    if not data:
        return 0.0
    n = len(data)
    cnt = collections.Counter(data)
    return -sum(c * math.log2(c / n) for c in cnt.values())


def _proxy_lzma_bytes(data: bytes) -> int:
    if not data:
        return 0
    return len(lzma.compress(data, preset=6))


def analyze_metablock(stream_path: Path, rate_rows: List[dict]) -> dict:
    """Parse exact 4.01 MB metadata block from coder_stream_501mb.bin."""
    t0 = time.time()
    with open(stream_path, "rb") as f:
        # Read first 15 MB (covers metadata + census header comfortably)
        buf = f.read(6_000_000)

    # First 3 lines are header, then 2 * 243,425 lines (Part A = 243,425, Part B = 243,425)
    # Find line boundaries
    pos = 0
    lines: List[bytes] = []
    need = 3 + 2 * REF_PAGES
    for _ in range(need):
        nl = buf.find(b"\n", pos)
        if nl < 0:
            raise RuntimeError(f"Metadata block ended early at line {len(lines)}")
        lines.append(buf[pos:nl])
        pos = nl + 1

    meta_end = pos
    hdr_lines = lines[:3]
    part_a = lines[3 : 3 + REF_PAGES]
    part_b = lines[3 + REF_PAGES : 3 + 2 * REF_PAGES]

    # Map Part A & Part B byte boundaries onto stream_rate windows (Windows 1..8)
    part_a_end = sum(len(x) + 1 for x in lines[: 3 + REF_PAGES])
    part_b_end = meta_end

    # Dissect Part A: "<dpageid>+<b1_res>[\t<restr>]" OR "<dpageid>\t<raw_revid>[\t<restr>]"
    a_dpage = bytearray()
    a_b1_res = bytearray()
    a_raw_rev = bytearray()
    a_restr = bytearray()
    a_b1_cnt = 0
    a_b1_zero = 0
    a_b1_pm1 = 0
    a_raw_cnt = 0
    a_restr_cnt = 0
    a_b1_abs = []
    a_raw_revs = []
    a_page_ids = []
    cur_pid = 0
    a_b1_vals_by_page = []

    for ln in part_a:
        # Check for '+' B1 mark (0x2b)
        tab1 = ln.find(b"\t")
        if tab1 < 0:
            first = ln
            rest = b""
        else:
            first = ln[:tab1]
            rest = ln[tab1 + 1 :]
        plus = first.find(b"+")
        if plus >= 0:
            dp_s = first[:plus]
            res_s = first[plus + 1 :]
            a_b1_cnt += 1
            a_dpage.extend(dp_s + b"\n")
            a_b1_res.extend(res_s + b"\n")
            if rest:
                a_restr_cnt += 1
                a_restr.extend(rest + b"\n")
            try:
                rv = int(res_s)
                av = abs(rv)
                if av == 0:
                    a_b1_zero += 1
                if av <= 1:
                    a_b1_pm1 += 1
                a_b1_abs.append(av)
            except ValueError:
                pass
            try:
                cur_pid += int(dp_s)
            except ValueError:
                pass
            a_page_ids.append(cur_pid)
            a_b1_vals_by_page.append(True)
        else:
            # Non-B1 (raw revid >= 17M or base-100 encoded)
            a_raw_cnt += 1
            a_dpage.extend(first + b"\n")
            tab2 = rest.find(b"\t")
            if tab2 >= 0:
                rv_s = rest[:tab2]
                rs_s = rest[tab2 + 1 :]
                a_raw_rev.extend(rv_s + b"\n")
                a_restr_cnt += 1
                a_restr.extend(rs_s + b"\n")
            else:
                a_raw_rev.extend(rest + b"\n")
                rv_s = rest
            try:
                cur_pid += int(first)
            except ValueError:
                pass
            a_page_ids.append(cur_pid)
            a_b1_vals_by_page.append(False)
            if rv_s.isdigit():
                a_raw_revs.append((cur_pid, int(rv_s)))

    # Dissect Part B: "<ts_field>[\t<author_field>]"
    b_ts = bytearray()
    b_auth_mark = bytearray()
    b_auth_inline = bytearray()
    b_ip_cnt = 0
    b_mark_cnt = 0
    b_inline_cnt = 0
    b_empty_auth = 0
    ip_re = re.compile(rb"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")

    for ln in part_b:
        tab = ln.find(b"\t")
        if tab < 0:
            b_ts.extend(ln + b"\n")
            b_empty_auth += 1
        else:
            b_ts.extend(ln[:tab] + b"\n")
            au = ln[tab + 1 :]
            if len(au) <= 2:
                b_mark_cnt += 1
                b_auth_mark.extend(au + b"\n")
            else:
                b_inline_cnt += 1
                b_auth_inline.extend(au + b"\n")
                if ip_re.match(au):
                    b_ip_cnt += 1

    # Measure raw & lzma-6 proxy for each sub-field
    fields = {
        "part_a_total": bytes(b"\n".join(part_a) + b"\n"),
        "part_a_dpageid": bytes(a_dpage),
        "part_a_b1_residual": bytes(a_b1_res),
        "part_a_raw_revid": bytes(a_raw_rev),
        "part_a_restrictions": bytes(a_restr),
        "part_b_total": bytes(b"\n".join(part_b) + b"\n"),
        "part_b_timestamps": bytes(b_ts),
        "part_b_author_marks": bytes(b_auth_mark),
        "part_b_author_inline_ips": bytes(b_auth_inline),
    }
    field_stats = {}
    for k, v in fields.items():
        lz = _proxy_lzma_bytes(v)
        sh = _shannon_bits(v) / 8.0
        field_stats[k] = {
            "raw_b": len(v),
            "order0_b": round(sh),
            "lzma6_b": lz,
            "lzma6_bpb": round(8.0 * lz / len(v), 4) if v else 0.0,
        }

    # Window-by-window alignment of Part A vs Part B inside windows 1..8
    win_map = []
    for r in rate_rows[:9]:
        lo, hi = r["from"], r["to"]
        if hi <= part_a_end:
            reg = "Part A (page_id + rev_id)"
        elif lo >= part_a_end and hi <= part_b_end:
            reg = "Part B (timestamp + author)"
        elif lo < part_a_end < hi:
            reg = f"Part A->B split @{part_a_end:,}"
        elif lo < part_b_end < hi:
            reg = f"Part B->Census split @{part_b_end:,}"
        else:
            reg = "Census metadata"
        win_map.append(
            {
                "win": r["idx"],
                "from": lo,
                "to": hi,
                "coded_b": r["coded_b"],
                "bpb": r["bpb"],
                "region": reg,
            }
        )

    # Check raw revid (>=17M) predictability: correlation with page_id / sorted order!
    raw_rev_stats = {}
    if len(a_raw_revs) > 100:
        revs_only = [rv for _, rv in a_raw_revs]
        # Simple delta of consecutive raw revids in stream order vs sorted order
        diffs = [abs(revs_only[i] - revs_only[i - 1]) for i in range(1, len(revs_only))]
        raw_rev_stats = {
            "digit_raw_rev_count": len(a_raw_revs),
            "min_rev": min(revs_only),
            "max_rev": max(revs_only),
            "median_stream_abs_diff": sorted(diffs)[len(diffs) // 2],
        }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "header_bytes": sum(len(x) + 1 for x in hdr_lines),
        "part_a_bytes": part_a_end - sum(len(x) + 1 for x in hdr_lines),
        "part_b_bytes": part_b_end - part_a_end,
        "meta_end_offset": meta_end,
        "part_a_counts": {
            "b1_interp": a_b1_cnt,
            "b1_exact_zero": a_b1_zero,
            "b1_within_pm1": a_b1_pm1,
            "raw_revid_non_b1": a_raw_cnt,
            "restrictions": a_restr_cnt,
        },
        "part_b_counts": {
            "author_marks": b_mark_cnt,
            "author_inline_total": b_inline_cnt,
            "author_inline_ipv4": b_ip_cnt,
            "author_empty": b_empty_auth,
        },
        "raw_rev_stats": raw_rev_stats,
        "fields": field_stats,
        "windows_1_to_9": win_map,
    }


# ---------------------------------------------------------------------------
# 8-core parallel full 1 GB enwik9 bot/template cluster discovery
# ---------------------------------------------------------------------------

# Compiled regexes for worker processes
_RE_PAGE = re.compile(rb"<page>(.*?)</page>", re.S)
_RE_TITLE = re.compile(rb"<title>(.*?)</title>", re.S)
_RE_TEXT = re.compile(rb"<text[^>]*>(.*?)</text>", re.S)
_RE_REDIRECT = re.compile(rb"^\s*#redirect\b", re.I)

# Known bot / semi-structured Wikipedia classes in March 2006 enwik9
_CLUSTER_PATTERNS = [
    ("us_census_2000_REF", re.compile(rb"according to the \[\[United States Census Bureau\]\]|as of the \[\[census\]\] of \[\[2000\]\]", re.I)),
    ("french_communes", re.compile(rb"is a \[\[communes of France\|commune\]\] in the \[\[|commune in the .*?\[\[departments of France\|department\]\]", re.I)),
    ("italian_comuni", re.compile(rb"is a ''\[\[comune\]\]''|is a \[\[comune\]\] \(municipality\) in the \[\[Province of", re.I)),
    ("german_municipalities", re.compile(rb"is a (?:municipality|town|city) in the district of \[\[|is a \[\[Gemeinde\]\]", re.I)),
    ("polish_places", re.compile(rb"is a (?:town|village|city) in .*?\[\[Voivodeships of Poland|in \[\[Poland\]\]\.", re.I)),
    ("swiss_municipalities", re.compile(rb"is a \[\[Municipalities of Switzerland\|municipality\]\] in the", re.I)),
    ("spanish_municipalities", re.compile(rb"is a municipality located in the province of \[\[", re.I)),
    ("calendar_years_days", re.compile(rb"is the \d+(?:st|nd|rd|th) day of the year in the \[\[Gregorian calendar\]\]|Year \d+.*?\[\[Common Era\]\]|==\s*Events\s*==.*?==\s*Births\s*==.*?==\s*Deaths\s*==", re.S | re.I)),
    ("minor_planets_asteroids", re.compile(rb"is a \[\[main-belt\]\] \[\[asteroid\]\]|is an \[\[asteroid\]\]|\{\{Infobox Planet|\[\[Minor planet\]\]", re.I)),
    ("ngc_ic_astronomy", re.compile(rb"is a (?:spiral|elliptical|lenticular|irregular|barred spiral)?\s*\[\[galaxy\]\]|is an? (?:open|globular) \[\[star cluster\]\]|New General Catalogue", re.I)),
    ("taxobox_species", re.compile(rb"\{\{Taxobox|Taxobox_begin", re.I)),
    ("us_counties", re.compile(rb"is a \[\[county\]\] located in the \[\[U\.S\. state\]\] of \[\[", re.I)),
    ("airports_iata", re.compile(rb"\{\{Infobox Airport|\[\[IATA airport code\|IATA\]\]|ICAO:", re.I)),
    ("highways_routes", re.compile(rb"\{\{Infobox (?:road|U\.S\. Route|Interstate)|is a (?:state highway|U\.S\. Highway|Interstate Highway)", re.I)),
    ("area_codes_zip", re.compile(rb"is a telephone \[\[area code\]\]|is a \[\[ZIP code\]\]", re.I)),
    ("disambiguation", re.compile(rb"\{\{disambig|\{\{hndis|\{\{geodis|may refer to:", re.I)),
    ("lists_of", re.compile(rb"^List of |^Lists of ", re.I)),
    ("stub_templates", re.compile(rb"\{\{[a-zA-Z0-9_-]+-stub\}\}")),
    ("infobox_any", re.compile(rb"\{\{Infobox[_ ]", re.I)),
    ("wikitable_heavy", re.compile(rb"\{\|\s*(?:class=|border=|cellpadding=)", re.I)),
    ("coord_geo", re.compile(rb"\{\{coor[_ ](?:d|dm|dms)|located at \d+\xc2\xb0\d+", re.I)),
    ("bible_verses_chapters", re.compile(rb"Book of |Gospel of |Epistle to ", re.I)),
    ("chemical_elements_compounds", re.compile(rb"\{\{chembox|\{\{elementbox", re.I)),
    ("albums_songs_music", re.compile(rb"\{\{Infobox Album|\{\{Infobox Single|is the (?:debut|second|third|fourth|fifth|\w+) (?:studio )?album by", re.I)),
    ("films_movies", re.compile(rb"\{\{Infobox Film|is a \[\[\d{4} in film\|\d{4}\]\] .*?film", re.I)),
    ("biographies_living_dead", re.compile(rb"\(\[\[[\w\s]+\]\],\s*\[\[\d{4}\]\]\s*(?:\xe2\x80\x93|-|&ndash;)", re.I)),
]

_RE_INFOBOX_NAME = re.compile(rb"\{\{\s*([Ii]nfobox[ _][^|}\n]{1,40})")
_RE_STUB_NAME = re.compile(rb"\{\{\s*([a-zA-Z0-9_-]{2,32}-stub)\s*\}\}")
_RE_NORM_NUM = re.compile(rb"\b\d+\b")
_RE_NORM_LINK = re.compile(rb"\[\[[^\]]{1,60}\]\]")
_RE_WS = re.compile(rb"\s+")


def _scan_enwik9_chunk(args: Tuple[str, int, int]) -> dict:
    path, start, end = args
    # Align start to next <page>, extend end past closing </page>
    with open(path, "rb") as f:
        f.seek(start)
        # Read chunk + 2 MB overlap to capture boundary page cleanly
        raw = f.read((end - start) + 2_000_000)

    first_page = raw.find(b"<page>")
    if first_page < 0 or start + first_page >= end:
        return {}

    limit_in_raw = end - start
    pos = first_page

    n_pages = 0
    n_redirects = 0
    redirect_bytes = 0
    total_text_bytes = 0
    total_page_bytes = 0

    cluster_cnt = collections.Counter()
    cluster_bytes = collections.Counter()
    cluster_sample_titles: Dict[str, List[str]] = collections.defaultdict(list)
    infobox_cnt = collections.Counter()
    infobox_bytes = collections.Counter()
    stub_cnt = collections.Counter()
    prefix_cnt = collections.Counter()
    prefix_bytes = collections.Counter()
    prefix_sample: Dict[str, str] = {}

    while pos < limit_in_raw:
        p_end = raw.find(b"</page>", pos)
        if p_end < 0:
            break
        page = raw[pos : p_end + 7]
        pos = raw.find(b"<page>", p_end + 7)
        if pos < 0:
            pos = limit_in_raw

        n_pages += 1
        plen = len(page)
        total_page_bytes += plen

        tm = _RE_TITLE.search(page)
        title = tm.group(1) if tm else b""
        txm = _RE_TEXT.search(page)
        text = txm.group(1) if txm else b""
        tlen = len(text)
        total_text_bytes += tlen

        if _RE_REDIRECT.match(text):
            n_redirects += 1
            redirect_bytes += plen
            continue

        # Test known clusters (check title for lists_of, text head+body for others)
        head = text[:2500]
        for cname, pat in _CLUSTER_PATTERNS:
            target = title if cname == "lists_of" else head
            if pat.search(target):
                cluster_cnt[cname] += 1
                cluster_bytes[cname] += tlen
                if len(cluster_sample_titles[cname]) < 3:
                    cluster_sample_titles[cname].append(title.decode("utf-8", "replace"))

        # Top Infobox types
        im = _RE_INFOBOX_NAME.search(head)
        if im:
            iname = im.group(1).strip().lower().replace(b"_", b" ").decode("utf-8", "replace")
            infobox_cnt[iname] += 1
            infobox_bytes[iname] += tlen

        # Top stub templates (tail of article)
        sm = _RE_STUB_NAME.search(text[-600:])
        if sm:
            sname = sm.group(1).lower().decode("utf-8", "replace")
            stub_cnt[sname] += 1

        # Auto-discover recurring boilerplate sentence structures:
        # Strip leading bold title "'''Title''' ", normalize [[links]] -> [L] and numbers -> #
        # Find first " is a " / " is an " / " was a " / " are " or first 160 bytes
        first_line = text[:260]
        if first_line.startswith(b"'''"):
            end_b = first_line.find(b"'''", 3)
            if 0 < end_b < 80:
                first_line = b"TITLE" + first_line[end_b + 3 :]
        norm = _RE_NORM_LINK.sub(b"[L]", first_line)
        norm = _RE_NORM_NUM.sub(b"#", norm)
        norm = _RE_WS.sub(b" ", norm).strip()
        words = norm.split(b" ")
        if len(words) >= 8:
            sig = b" ".join(words[:10]).decode("utf-8", "replace")
            prefix_cnt[sig] += 1
            prefix_bytes[sig] += tlen
            if sig not in prefix_sample:
                prefix_sample[sig] = title.decode("utf-8", "replace")

    # Keep only signatures with >= 5 occurrences in this chunk to keep IPC tiny
    top_pref = {
        k: (prefix_cnt[k], prefix_bytes[k], prefix_sample[k])
        for k, v in prefix_cnt.items()
        if v >= 5
    }
    return {
        "n_pages": n_pages,
        "n_redirects": n_redirects,
        "redirect_bytes": redirect_bytes,
        "total_text_bytes": total_text_bytes,
        "total_page_bytes": total_page_bytes,
        "cluster_cnt": dict(cluster_cnt),
        "cluster_bytes": dict(cluster_bytes),
        "cluster_samples": dict(cluster_sample_titles),
        "infobox_cnt": dict(infobox_cnt.most_common(60)),
        "infobox_bytes": {k: infobox_bytes[k] for k, _ in infobox_cnt.most_common(60)},
        "stub_cnt": dict(stub_cnt.most_common(60)),
        "top_pref": top_pref,
    }


def scan_enwik9_parallel(enwik9_path: Path, workers: int) -> dict:
    t0 = time.time()
    sz = enwik9_path.stat().st_size
    n_chunks = max(workers * 2, 8)
    step = sz // n_chunks
    tasks = []
    for i in range(n_chunks):
        s = i * step
        e = sz if i == n_chunks - 1 else (i + 1) * step
        tasks.append((str(enwik9_path), s, e))

    tot_pages = 0
    tot_redirs = 0
    tot_redir_b = 0
    tot_text_b = 0
    tot_page_b = 0
    c_cnt = collections.Counter()
    c_bytes = collections.Counter()
    c_samples: Dict[str, List[str]] = collections.defaultdict(list)
    ib_cnt = collections.Counter()
    ib_bytes = collections.Counter()
    st_cnt = collections.Counter()
    pr_cnt = collections.Counter()
    pr_bytes = collections.Counter()
    pr_sample: Dict[str, str] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_scan_enwik9_chunk, tasks):
            if not res:
                continue
            tot_pages += res["n_pages"]
            tot_redirs += res["n_redirects"]
            tot_redir_b += res["redirect_bytes"]
            tot_text_b += res["total_text_bytes"]
            tot_page_b += res["total_page_bytes"]
            for k, v in res["cluster_cnt"].items():
                c_cnt[k] += v
            for k, v in res["cluster_bytes"].items():
                c_bytes[k] += v
            for k, v in res["cluster_samples"].items():
                if len(c_samples[k]) < 3:
                    c_samples[k].extend(v[: 3 - len(c_samples[k])])
            for k, v in res["infobox_cnt"].items():
                ib_cnt[k] += v
            for k, v in res["infobox_bytes"].items():
                ib_bytes[k] += v
            for k, v in res["stub_cnt"].items():
                st_cnt[k] += v
            for k, (cnt, bts, samp) in res["top_pref"].items():
                pr_cnt[k] += cnt
                pr_bytes[k] += bts
                if k not in pr_sample:
                    pr_sample[k] = samp

    # Calibration from cmix-neif-2.0 README:
    # US Census 2000 shrank coder stream by ~47 MB -> saved ~4.4 CPU hours & ~273 KB net!
    # Ratio: ~0.094 CPU hours per MB of stream removed.
    clusters_ranked = []
    for k, cnt in c_cnt.most_common():
        raw_mb = c_bytes[k] / 1e6
        # Coder stream is ~0.50x of raw enwik9 text (dictionary + XML stripped)
        est_stream_mb = raw_mb * 0.55
        clusters_ranked.append(
            {
                "cluster": k,
                "articles": cnt,
                "raw_text_mb": round(raw_mb, 3),
                "avg_bytes": round(c_bytes[k] / max(cnt, 1)),
                "est_stream_mb": round(est_stream_mb, 3),
                "max_cpu_hrs_if_templated": round(est_stream_mb * 0.094, 2),
                "samples": c_samples[k],
            }
        )

    top_infoboxes = [
        {"infobox": k, "articles": cnt, "raw_text_mb": round(ib_bytes[k] / 1e6, 3)}
        for k, cnt in ib_cnt.most_common(30)
    ]
    top_stubs = [{"stub": k, "articles": cnt} for k, cnt in st_cnt.most_common(30)]
    top_boilerplate = [
        {
            "signature": k,
            "articles": cnt,
            "raw_text_mb": round(pr_bytes[k] / 1e6, 3),
            "sample_title": pr_sample[k],
        }
        for k, cnt in pr_cnt.most_common(40)
    ]

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "workers": workers,
        "total_pages": tot_pages,
        "redirects": tot_redirs,
        "redirect_raw_mb": round(tot_redir_b / 1e6, 3),
        "total_text_mb": round(tot_text_b / 1e6, 3),
        "clusters": clusters_ranked,
        "top30_infoboxes": top_infoboxes,
        "top30_stubs": top_stubs,
        "top40_auto_boilerplate": top_boilerplate,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="8-core forensic goldmine scanner for enwik9 + cmix-neif-2.0")
    ap.add_argument("--enwik9", type=str, required=True, help="Path to 1 GB enwik9")
    ap.add_argument("--stream", type=str, required=True, help="Path to 501,062,281 B coder_stream_501mb.bin")
    ap.add_argument("--out", type=str, default="/tmp/option_a_goldmines.json", help="Output JSON path")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Parallel worker processes")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    rate_rows = load_stream_rate(repo_root)
    rate_report = analyze_stream_rate(rate_rows)

    print("=" * 96, flush=True)
    print("GOLDMINE 1: doc/stream_rate.tsv Exact Zone Breakdown (85,417,870 B coded payload)", flush=True)
    print("=" * 96, flush=True)
    print(f"  {'Zone':36s} | {'Raw MB':>8s} | {'Coded MB':>8s} | {'Share':>6s} | {'Avg bpb':>8s} | {'Peak bpb':>8s}")
    for z in rate_report["zones"]:
        print(
            f"  {z['zone']:36s} | {z['raw_mb']:8.3f} | {z['coded_mb']:8.3f} | "
            f"{z['pct_of_payload']:5.2f}% | {z['avg_bpb']:8.4f} | {z['peak_bpb']:8.4f}"
        )

    print("\n" + "=" * 96, flush=True)
    print("GOLDMINE 2: 4.01 MB Metadata Block Field-by-Field Entropy Anatomy (1,151 KB coded!)", flush=True)
    print("=" * 96, flush=True)
    meta_report = analyze_metablock(Path(args.stream), rate_rows)
    print(
        f"  Parsed {REF_PAGES:,} Part-A + {REF_PAGES:,} Part-B lines in {meta_report['elapsed_s']}s "
        f"(Part A={meta_report['part_a_bytes']:,} B, Part B={meta_report['part_b_bytes']:,} B, "
        f"meta_end={meta_report['meta_end_offset']:,} B)"
    )
    print(f"  Part A: {meta_report['part_a_counts']}")
    print(f"  Part B: {meta_report['part_b_counts']}")
    if meta_report["raw_rev_stats"]:
        print(f"  Raw RevIDs (>=17M): {meta_report['raw_rev_stats']}")
    print(f"  {'Field':28s} | {'Raw B':>10s} | {'Order-0 B':>10s} | {'LZMA-6 B':>10s} | {'LZMA bpb':>8s}")
    for k, st in meta_report["fields"].items():
        print(
            f"  {k:28s} | {st['raw_b']:10,d} | {st['order0_b']:10,d} | "
            f"{st['lzma6_b']:10,d} | {st['lzma6_bpb']:8.4f}"
        )
    print("  Windows 1..9 alignment:")
    for w in meta_report["windows_1_to_9"]:
        print(
            f"    Win {w['win']:2d} [{w['from']:9,d}..{w['to']:9,d}] "
            f"coded={w['coded_b']:7,d} B ({w['bpb']:6.4f} bpb) | {w['region']}"
        )

    print("\n" + "=" * 96, flush=True)
    print(f"GOLDMINE 3: Full 1 GB enwik9 Bot/Template Cluster Discovery ({args.workers} CPU cores)", flush=True)
    print("=" * 96, flush=True)
    enwik_report = scan_enwik9_parallel(Path(args.enwik9), args.workers)
    print(
        f"  Scanned {enwik_report['total_pages']:,} pages ({enwik_report['redirects']:,} redirects, "
        f"{enwik_report['total_text_mb']:.2f} MB text) in {enwik_report['elapsed_s']}s!"
    )
    print(f"  {'Cluster':28s} | {'Pages':>7s} | {'Raw MB':>8s} | {'EstStr MB':>9s} | {'MaxCPUh':>7s} | Samples")
    for c in enwik_report["clusters"]:
        samps = ", ".join(c["samples"][:2])
        print(
            f"  {c['cluster']:28s} | {c['articles']:7,d} | {c['raw_text_mb']:8.2f} | "
            f"{c['est_stream_mb']:9.2f} | {c['max_cpu_hrs_if_templated']:7.2f} | {samps[:40]}"
        )
    print("\n  Top 15 Recurring Infoboxes:")
    for ib in enwik_report["top30_infoboxes"][:15]:
        print(f"    {ib['infobox']:36s} | {ib['articles']:6,d} pages | {ib['raw_text_mb']:6.2f} MB")
    print("\n  Top 20 Auto-Discovered Recurring Article Openings (non-redirect):")
    for bp in enwik_report["top40_auto_boilerplate"][:20]:
        print(f"    {bp['articles']:6,d} pages | {bp['raw_text_mb']:6.2f} MB | {bp['signature'][:70]}")

    report = {
        "stream_rate": rate_report,
        "metablock": meta_report,
        "enwik9_clusters": enwik_report,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Goldmines report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
