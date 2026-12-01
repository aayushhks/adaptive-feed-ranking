"""Loopback-only JSON inference API and offline-to-HTTP replay verifier."""
import argparse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from threading import Thread
from time import perf_counter_ns
from urllib.parse import parse_qs, urlsplit
import numpy as np
from threadpoolctl import threadpool_limits
from .benchmark import ARCHIVE_SHA256, digest
from .sequence_serving import load_bundle, recommend

POLICIES = ("router", "ordered", "itemcf")


def handler(bundle):
    class InferenceHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Avoid writing user IDs, request URLs or returned recommendations to logs.
            pass

        def reply(self, code, payload):
            body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path)
            if path.path == "/healthz":
                return self.reply(200, {"ready": True})
            if path.path != "/v1/recommendations":
                return self.reply(404, {"error":"route not found"})
            try:
                args = parse_qs(path.query, keep_blank_values=True, strict_parsing=True, max_num_fields=2)
                if set(args) - {"user","policy"} or len(args.get("user", [])) != 1 or len(args.get("policy", [])) > 1:
                    raise ValueError()
                uid = args["user"][0]
                mode = args.get("policy", ["router"])[0]
                if not (uid.isascii() and uid.isdecimal() and len(uid) <= 19 and int(uid) <= 2**63-1 and mode in POLICIES):
                    raise ValueError()
            except ValueError:
                return self.reply(400, {"error":"expected one nonnegative integer user and optional policy: router, ordered, or itemcf"})
            self.reply(200, recommend(bundle, int(uid), mode))
    return InferenceHandler


def open_server(bundle, port=0):
    return HTTPServer(("127.0.0.1", port), handler(bundle))


def request(port, path):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def replay(bundle, known_limit=64):
    users = sorted(bundle[0].index.uid)
    known = np.random.default_rng(73).choice(users,min(known_limit,len(users)),replace=False)
    probes = [*map(int,known),int(max(users))+1]
    samples = {p:[] for p in POLICIES}
    with open_server(bundle) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            if request(port, "/healthz") != (200, {"ready":True}):
                raise RuntimeError("service readiness failed")
            rng = np.random.default_rng(74)
            for p in POLICIES:
                request(port,f"/v1/recommendations?user={probes[0]}&policy={p}")
            for uid in probes:
                for policy in rng.permutation(POLICIES):
                    expected = recommend(bundle,uid,policy)
                    start = perf_counter_ns()
                    status, actual = request(port, f"/v1/recommendations?user={uid}&policy={policy}")
                    elapsed = (perf_counter_ns()-start)/1e6
                    if status != 200 or actual != expected:
                        raise ValueError("HTTP response differs from direct inference")
                    samples[policy].append(elapsed)
        finally:
            server.shutdown()
            thread.join()
    return {"known_users":len(known),"unknown_users":1,"policies":list(POLICIES),"exact_responses":3*len(probes),
            "boundary":"warm localhost client-to-service round trip including JSON and new TCP connection; serial requests, not a load test",
            "requests_per_policy":len(probes),"latency":{p:dict(zip(("p50_ms","p95_ms"),map(float,np.percentile(t,[50,95])))) for p,t in samples.items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    cmd = sub.add_parser("serve")
    cmd.add_argument("bundle",type=Path)
    cmd.add_argument("--port",type=int,default=8090)
    cmd = sub.add_parser("replay")
    cmd.add_argument("bundle",type=Path)
    cmd.add_argument("--output",type=Path,required=True)
    parsed=cli.parse_args()
    with threadpool_limits(limits=1):
        snap=load_bundle(parsed.bundle)
        if parsed.action=="serve":
            with open_server(snap,parsed.port) as server:
                print(f"Serving on http://127.0.0.1:{server.server_port}",flush=True)
                server.serve_forever()
        else:
            if parsed.output.exists():
                raise FileExistsError(parsed.output)
            result=replay(snap) | {"snapshot_sha256":digest(parsed.bundle),"archive_sha256":ARCHIVE_SHA256,
                                   "api_source_sha256":digest(Path(__file__))}
            parsed.output.parent.mkdir(parents=True,exist_ok=True)
            with parsed.output.open("x") as out:
                out.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
            print("Exact HTTP responses:",result["exact_responses"])
