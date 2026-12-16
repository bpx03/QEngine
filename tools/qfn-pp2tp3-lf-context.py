"""Write the LF-only runtime overlay build context to stdout; keep CUDA layers intact."""
import io
import subprocess
import sys
import tarfile

REV = "5f053bdf43c2ace36e7cb6a28682c5867bff67ac"
archive = subprocess.check_output([
    "git", "-c", "core.autocrlf=false", "archive", "--format=tar", REV,
    "Dockerfile", "server",
])
with tarfile.open(fileobj=io.BytesIO(archive)) as source:
    files = [member for member in source if member.isfile()]
    payload = {member.name: source.extractfile(member).read() for member in files}
for name, data in payload.items():
    if name == "Dockerfile" or name.endswith((".sh", ".py")):
        if b"\r" in data:
            sys.exit(f"CR byte in {name}")
        print(f"LF: {name}", file=sys.stderr)
marker = b"COPY <<'EOF' /usr/local/bin/qengine-entrypoint\n"
_, found, tail = payload["Dockerfile"].partition(marker)
entrypoint, end, _ = tail.partition(b"\nEOF\n")
if not found or not end or not entrypoint.startswith(b"#!/usr/bin/env bash\n"):
    sys.exit("Cannot extract the campaign entrypoint")

with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.USTAR_FORMAT) as context:
    for member in files:
        if member.name.startswith("server/"):
            context.addfile(member, io.BytesIO(payload[member.name]))
    extras = {
        "qengine-entrypoint": entrypoint + b"\n",
        "Dockerfile": (
            b"FROM qengine:vision-pp2tp3-5f053bd\n"
            b"COPY server/ /app/server/\n"
            b"COPY --chmod=755 qengine-entrypoint /usr/local/bin/qengine-entrypoint\n"
        ),
    }
    for name, data in extras.items():
        member = tarfile.TarInfo(name)
        member.size = len(data)
        context.addfile(member, io.BytesIO(data))
