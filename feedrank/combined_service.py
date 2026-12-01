"""Loopback API for a frozen combined profile; exercise the same code as the offline report."""
import argparse
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from pathlib import Path
from threading import Thread
import pandas as pd
from threadpoolctl import threadpool_limits
from feedstack.serving import make_handler
from .benchmark import digest
from .combined import BUDGET,TOP,MMR,PROFILES,Pipeline


class Endpoint:
    def __init__(self,engine,profile):
        if profile not in PROFILES:
            raise ValueError("unknown profile")
        self.engine,self.profile=engine,profile
        self.spec={"policy":{"candidate_budget":BUDGET}}
        self.diversity=profile=="hybrid_sequence_diverse"
        self.strength=MMR if self.diversity else 0.

    def recommend(self,users,k):
        if type(k) is not int or not 1<=k<=TOP:
            raise ValueError("k must be 1 to 20")
        if not isinstance(users,list) or not 1<=len(users)<=100 or any(type(u) is not int or not 0<=u<2**63 for u in users):
            raise ValueError("send 1 to 100 nonnegative signed 64-bit user IDs")
        return pd.DataFrame([(u,int(v)) for u in dict.fromkeys(users) for v in self.engine.recommend(u,self.profile)[:k]],
                            columns=["user_id","video_id"])


def replay(engine):
    # Independently compute expected output through the joint offline evaluator.
    users=list(map(int,sorted(engine.users)[::max(1,len(engine.users)//16)][:16]))+[max(engine.users)+1]
    offline={u:engine.lists(u)[1] for u in users}
    for policy in PROFILES:
        with HTTPServer(("127.0.0.1",0),make_handler(Endpoint(engine,policy))) as server:
            t=Thread(target=server.serve_forever,daemon=True);t.start()
            try:
                conn=HTTPConnection("127.0.0.1",server.server_port,timeout=20)
                try:
                    conn.request("POST","/recommend",json.dumps({"user_ids":users,"k":TOP}),{"Content-Type":"application/json"})
                    resp=conn.getresponse();body=json.loads(resp.read())
                finally:
                    conn.close()
                got={r["user_id"]:r["video_ids"] for r in body["recommendations"]}
                if resp.status!=200 or body["profile"]!=policy or got!={u:list(map(int,offline[u][policy])) for u in users}:
                    raise ValueError("HTTP/offline mismatch")
            finally:
                server.shutdown();t.join()
    return {"requests":len(PROFILES),"profiles":list(PROFILES),"known_users":len(users)-1,"unknown_users":1,
            "exact_top20_lists":len(users)*len(PROFILES),"scope":"serial localhost; no production traffic or latency claim"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("serve","replay"))
    for n in ("archive","tower","sequence","sequence_report","combined_report"):
        p.add_argument(n,type=Path)
    p.add_argument("--profile",choices=PROFILES)
    p.add_argument("--port",type=int,default=8091)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        report=json.loads(a.combined_report.read_text())
        if digest(a.tower)!=report["tower_snapshot_sha256"] or digest(a.sequence)!=report["sequence_snapshot_sha256"]:
            raise ValueError("snapshots do not match the combined report")
        engine=Pipeline(a.archive,a.tower,a.sequence,a.sequence_report)
        if a.action=="serve":
            endpoint=Endpoint(engine,a.profile or report["selected_on_validation"])
            with HTTPServer(("127.0.0.1",a.port),make_handler(endpoint)) as server:
                print(f"Ready on http://127.0.0.1:{server.server_port} ({endpoint.profile})",flush=True)
                server.serve_forever()
        else:
            if not a.output or a.output.exists():
                raise ValueError("supply a fresh --output for the replay")
            evidence=replay(engine)|{"combined_report_sha256":digest(a.combined_report),"service_sha256":digest(Path(__file__))}
            a.output.parent.mkdir(parents=True,exist_ok=True)
            with a.output.open("x") as f: f.write(json.dumps(evidence,indent=2)+"\n")
            print(evidence["exact_top20_lists"],"top-20 lists verified")
