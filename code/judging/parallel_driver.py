"""Parallel machine-rejudge driver. Concurrent OpenRouter calls, single-writer log,
idempotent resume from the append-only log. Never retries on content/labels, only on the
contract's technical/schema failure classes."""
import json, os, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import collector as CO

def load_accepted(raw_path):
    keys=set()
    if os.path.exists(raw_path):
        for line in open(raw_path,encoding="utf-8"):
            try: r=json.loads(line)
            except: continue
            if r.get("accepted"): keys.add((r["blind_id"],r["judge"]))
    return keys

def run_one(api_key, order_rec, user, assistant, template):
    """Execute up to MAX_ATTEMPTS for a single (target, judge). Returns list of attempt records."""
    bid=order_rec["blind_id"]; jname=order_rec["judge"]; jid=order_rec["judge_id"]
    prompt=CO.build_prompt(template, user, assistant)
    phash=CO.prompt_hash(prompt)
    out=[]
    for attempt in range(1, CO.MAX_ATTEMPTS+1):
        ok,parsed,status=CO._one_call(api_key,jid,prompt)
        acc,text,labels,reason=CO.accepted(ok,parsed,status)
        usage=(parsed.get("usage") or {}) if ok else {}
        ts=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
        rec={"ts":ts,"blind_id":bid,"judge":jname,"judge_id":jid,"attempt":attempt,
             "http_status":status,"accepted":acc,"reason":reason,
             "requested_model":jid,"returned_model":parsed.get("model") if ok else None,
             "provider":parsed.get("provider") if ok else None,"response_id":parsed.get("id") if ok else None,
             "temperature":CO.TEMPERATURE,"top_p":CO.TOP_P,"max_tokens":CO.MAX_TOKENS,"seed":CO.SEED,
             "usage":usage,"reported_cost":usage.get("cost"),"prompt_sha256":phash,
             "raw_text":text if ok else None,"parsed":labels,"error_payload":None if ok else parsed}
        out.append(rec)
        if acc: break
        if not CO.should_retry(ok,status,reason): break
        time.sleep(CO.RETRY_BACKOFF_S*attempt)
    return out

def run_parallel(api_key, order, text_by_blind, template, raw_path, max_workers=16,
                 progress_every=500):
    accepted=load_accepted(raw_path)
    todo=[r for r in order if (r["blind_id"],r["judge"]) not in accepted]
    lock=threading.Lock()
    fh=open(raw_path,"a",encoding="utf-8")
    done={"n":len(accepted)}; spend={"v":0.0}; blocked={"rec":None}; t0=time.time()
    def write(records):
        with lock:
            for rec in records:
                fh.write(json.dumps(rec,ensure_ascii=False)+"\n")
            fh.flush(); os.fsync(fh.fileno())
            last=records[-1]
            if last["accepted"]:
                done["n"]+=1; spend["v"]+=(last.get("reported_cost") or 0.0)
                if done["n"] % progress_every == 0:
                    print(f"progress: {done['n']} accepted, spend=${spend['v']:.4f}, {time.time()-t0:.0f}s", flush=True)
            else:
                blocked["rec"]=last
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs={}
        for r in todo:
            u,a=text_by_blind[r["blind_id"]]
            futs[ex.submit(run_one, api_key, r, u, a, template)]=r
        for fut in as_completed(futs):
            write(fut.result())
    fh.close()
    return done["n"], spend["v"], blocked["rec"]
