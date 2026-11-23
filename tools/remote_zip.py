#!/usr/bin/env python3
"""List or selectively extract members of a remote ZIP archive via HTTP range requests.

Large archives (e.g. DSEC's per-sequence image zips) can be inspected and partially
extracted without downloading the whole file. Standard library only.

Examples:
  python tools/remote_zip.py list URL --limit 20
  python tools/remote_zip.py extract URL OUT_DIR --include '*/disparity/image/*'
  python tools/remote_zip.py extract URL OUT.zip --zip --names-file wanted.txt

With --zip, the selected members are written into a new uncompressed local archive
(via OUT.zip.part, renamed only after verification) instead of loose files.
"""
import argparse
import fnmatch
import http.client
import io
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests with a read-ahead buffer."""

    def __init__(self, url, block_size=1 << 20, retries=5, timeout=120):
        self.url = url
        self.block_size = block_size
        self.retries = retries
        self.timeout = timeout
        self.pos = 0
        self._buf_start = 0
        self._buf = b""
        self.bytes_fetched = 0
        self._url = urllib.parse.urlsplit(url)
        self._target = self._url.path + (f"?{self._url.query}" if self._url.query else "")
        self._conn = None  # persistent (keep-alive) connection, re-opened after errors
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError(f"Server does not support range requests: {url}")
            self.size = int(resp.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self.pos

    def _connection(self):
        """Open (or reuse) the connection, honouring $https_proxy / $http_proxy / $no_proxy.

        Cluster compute nodes may reach the internet only through an HTTP proxy. urllib
        (used for the HEAD request) applies it automatically, http.client does not, so
        without this a direct connect just times out.
        """
        if self._conn is None:
            u = self._url
            https = u.scheme == "https"
            cls = http.client.HTTPSConnection if https else http.client.HTTPConnection
            proxy = urllib.request.getproxies().get(u.scheme)
            if proxy and not urllib.request.proxy_bypass(u.hostname):
                p = urllib.parse.urlsplit(proxy if "://" in proxy else f"http://{proxy}")
                self._conn = cls(p.hostname, p.port or 80, timeout=self.timeout)
                if https:
                    self._conn.set_tunnel(u.hostname, u.port or 443)  # CONNECT, then end-to-end TLS
                else:
                    self._target = self.url  # a plain-HTTP proxy takes the absolute URL
            else:
                self._conn = cls(u.hostname, u.port, timeout=self.timeout)
        return self._conn

    def _fetch(self, start, end):
        """Fetch bytes [start, end] inclusive over a reused connection, retrying on errors.

        Reusing one connection avoids a TLS handshake per request, which otherwise
        dominates when members are fetched one at a time.
        """
        for attempt in range(1, self.retries + 1):
            try:
                conn = self._connection()
                conn.request("GET", self._target, headers={"Range": f"bytes={start}-{end}"})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {resp.status}")
                if len(data) != end - start + 1:
                    raise RuntimeError(f"Short read: {len(data)} of {end - start + 1} bytes")
                self.bytes_fetched += len(data)
                return data
            except Exception as exc:  # noqa: BLE001 - retry any network failure
                if self._conn is not None:
                    self._conn.close()
                    self._conn = None
                if attempt == self.retries:
                    raise
                wait = 2 ** attempt
                print(f"[remote_zip] range fetch failed ({exc}); retry {attempt} in {wait}s",
                      file=sys.stderr)
                time.sleep(wait)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        buf_end = self._buf_start + len(self._buf)
        if not (self._buf_start <= self.pos and self.pos + n <= buf_end):
            # Refill the buffer starting at the current position.
            end = min(self.size, self.pos + max(n, self.block_size)) - 1
            self._buf = self._fetch(self.pos, end)
            self._buf_start = self.pos
        offset = self.pos - self._buf_start
        data = self._buf[offset:offset + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def prefetch(self, start, end):
        """Load bytes [start, end) into the buffer with one request, unless already buffered.

        Used to fetch exactly one archive member (local header + data), so skipped
        neighbouring members are never downloaded by the read-ahead.
        """
        end = min(end, self.size)
        if self._buf_start <= start and end <= self._buf_start + len(self._buf):
            return
        self._buf = self._fetch(start, end - 1)
        self._buf_start = start


def member_span(info):
    """Byte range [start, end) covering a member's local header and data.

    The local header's extra field may differ from the central directory's, so a
    generous margin is added; over-reading a few KB is harmless.
    """
    start = info.header_offset
    return start, start + 30 + len(info.filename.encode()) + 4096 + info.compress_size


def select_members(infos, includes, excludes, names):
    """Return the ZipInfo entries matching the include/exclude globs or an explicit name set."""
    selected = []
    for info in infos:
        if info.is_dir():
            continue
        name = info.filename
        if names is not None and name not in names:
            continue
        if includes and not any(fnmatch.fnmatch(name, pat) for pat in includes):
            continue
        if any(fnmatch.fnmatch(name, pat) for pat in excludes):
            continue
        selected.append(info)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List archive members")
    p_list.add_argument("url")
    p_list.add_argument("--limit", type=int, default=0, help="Print at most N entries (0 = all)")

    p_ext = sub.add_parser("extract", help="Extract selected members")
    p_ext.add_argument("url")
    p_ext.add_argument("out", help="Output directory, or output .zip path with --zip")
    p_ext.add_argument("--zip", action="store_true",
                       help="Write selected members into one local uncompressed zip at OUT")
    p_ext.add_argument("--include", action="append", default=[], help="Glob to keep (repeatable)")
    p_ext.add_argument("--exclude", action="append", default=[], help="Glob to drop (repeatable)")
    p_ext.add_argument("--names-file", help="Text file with exact member names to extract")
    args = parser.parse_args()

    remote = HttpRangeFile(args.url)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 16)) as zf:
        infos = zf.infolist()
        if args.cmd == "list":
            n_files = sum(not i.is_dir() for i in infos)
            total = sum(i.file_size for i in infos)
            print(f"# {args.url}\n# archive {remote.size / 1e9:.2f} GB, {n_files} files, "
                  f"{total / 1e9:.2f} GB uncompressed")
            for i, info in enumerate(infos):
                if args.limit and i >= args.limit:
                    print(f"# ... {len(infos) - args.limit} more entries")
                    break
                print(f"{info.file_size:>12d}  {info.filename}")
            return

        names = None
        if args.names_file:
            with open(args.names_file) as fh:
                names = {line.strip() for line in fh if line.strip()}
        selected = select_members(infos, args.include, args.exclude, names)
        if names is not None:
            missing = names - {info.filename for info in selected}
            if missing:
                sys.exit(f"[remote_zip] {len(missing)} requested members not in archive, "
                         f"e.g. {sorted(missing)[:3]}")
        # Read in archive order so consecutive members are served from the read-ahead buffer.
        selected.sort(key=lambda info: info.header_offset)
        print(f"[remote_zip] extracting {len(selected)} of {len(infos)} entries to {args.out}")
        if args.zip:
            extract_to_zip(zf, selected, args.out, remote)
        else:
            extract_to_dir(zf, selected, args.out, remote)


def report_progress(k, total, remote, t0):
    if k % 200 == 0 or k == total:
        rate = remote.bytes_fetched / max(time.time() - t0, 1e-6) / 1e6
        print(f"[remote_zip] {k}/{total} files, "
              f"{remote.bytes_fetched / 1e9:.2f} GB fetched, {rate:.1f} MB/s", flush=True)


def extract_to_dir(zf, selected, out_dir, remote):
    """Write each selected member as a loose file; already-complete files are skipped."""
    t0 = time.time()
    for k, info in enumerate(selected, 1):
        dest = os.path.join(out_dir, info.filename)
        if not (os.path.exists(dest) and os.path.getsize(dest) == info.file_size):
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            remote.prefetch(*member_span(info))
            tmp = dest + ".part"
            with zf.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            os.replace(tmp, dest)
        report_progress(k, len(selected), remote, t0)


def extract_to_zip(zf, selected, out_zip, remote):
    """Copy the selected members into one uncompressed local archive, then verify it."""
    wanted = sorted((info.filename, info.file_size) for info in selected)
    if os.path.exists(out_zip):
        with zipfile.ZipFile(out_zip) as done:
            if sorted((i.filename, i.file_size) for i in done.infolist()) == wanted:
                print(f"[remote_zip] {out_zip} already complete, skipping")
                return
        print(f"[remote_zip] {out_zip} exists but differs from the selection; rebuilding")

    os.makedirs(os.path.dirname(out_zip) or ".", exist_ok=True)
    tmp = out_zip + ".part"
    t0 = time.time()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as dst:
        for k, info in enumerate(selected, 1):
            member = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            member.compress_type = zipfile.ZIP_STORED
            remote.prefetch(*member_span(info))
            with zf.open(info) as src, dst.open(member, "w", force_zip64=True) as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            report_progress(k, len(selected), remote, t0)

    with zipfile.ZipFile(tmp) as check:
        bad = check.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC check failed for {bad} in {tmp}")
        if sorted((i.filename, i.file_size) for i in check.infolist()) != wanted:
            raise RuntimeError(f"Archive contents do not match the selection: {tmp}")
    os.replace(tmp, out_zip)
    print(f"[remote_zip] wrote {out_zip}")


if __name__ == "__main__":
    main()
