"""Optional, bounded PDF text extraction in an isolated interpreter."""
import io
import json
import subprocess
import sys


def pages(raw: bytes):
    from .common import require
    require(len(raw) <= 8 * 1024**2, "PDF exceeds 8 MiB")
    try:
        job = subprocess.run([sys.executable, "-I", "-B", __file__], input=raw,
                             capture_output=True, timeout=15)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("PDF extraction timed out") from exc
    if job.returncode == 3:
        raise ValueError("install the pdf extra in this virtual environment")
    require(job.returncode == 0, "malformed, encrypted, oversized or empty PDF")
    yield from json.loads(job.stdout)


if __name__ == "__main__":
    try:
        import resource
        import pypdf
        if pypdf.__version__ != "6.14.2":
            sys.exit(3)
    except ImportError:
        sys.exit(3)
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)
        pypdf.filters.ZLIB_MAX_OUTPUT_LENGTH = 8 * 1024**2
        reader = pypdf.PdfReader(io.BytesIO(sys.stdin.buffer.read()), strict=True)
        if reader.is_encrypted or not 1 <= len(reader.pages) <= 100:
            sys.exit(2)
        result, total = [], 0
        for page in reader.pages:
            text = page.extract_text()
            total += len(text.encode("utf-8"))
            if not text.strip() or total > 2 * 1024**2:
                sys.exit(2)
            result.append(text)
        sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    except Exception:
        sys.exit(2)
