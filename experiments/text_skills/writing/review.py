"""Sample integrity checks and paired, order-randomized human review. Standard library only."""
from pathlib import Path
import argparse, json, random, unicodedata

HERE = Path(__file__).resolve().parent
DIMS = ("task", "logic", "details", "voice")
def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def unique(pairs):
    require(len(pairs)==len(dict(pairs)), "duplicate JSON key")
    return dict(pairs)

def read(path):
    result=[]
    for i,s in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        row=json.loads(s,object_pairs_hook=unique)
        require(isinstance(row,dict),f"{path}:{i} expects an object")
        result.append(row)
    return result

def index(path):
    items=read(path)
    result={x["id"]:x for x in items}
    require(len(items)==len(result),f"duplicate ID in {path}")
    return result

def norm(s):
    require(isinstance(s,str) and s.strip() and "<|" not in s,"invalid or empty text")
    return " ".join(unicodedata.normalize("NFKC",s).split())

def validate():
    s=read(HERE/"sft.jsonl")
    d=read(HERE/"preference.jsonl")
    dev=index(HERE/"dev_prompts.jsonl")
    keys=index(HERE/"dev_review.jsonl")
    require(len(s)==16 and len(d)==8 and len(dev)==8 and keys.keys()==dev.keys(),"incomplete demo")
    seen=set()
    for ex in s:
        m=ex["messages"]
        require(m and len(m)%2==0,"last answer missing")
        for i,t in enumerate(m):
            require(t["role"]==("user","assistant")[i%2],"bad role")
            v=norm(t["content"])
            if i%2==0: seen.add(v)
    for ex in d:
        seen.add(norm(ex["prompt"]))
        require(norm(ex["chosen"])!=norm(ex["rejected"]),"identical preference candidates")
    for item in dev.values():
        p=norm(item["prompt"])
        require(p not in seen,"prompt reused")
        seen.add(p)
    replies=[x["messages"][1]["content"] for x in s if x["messages"][0]["content"].startswith("精简等级")]
    require(len(replies)==4 and all(a.startswith("奶奶最爱") and a.endswith("葡萄。") for a in replies)
            and all(len(a)>len(b) for a,b in zip(replies,replies[1:])),"check grape examples")
    draft=s[0]["messages"][3]["content"].split("\n\n")
    require(len(draft)==4 and "\n" not in s[0]["messages"][-1]["content"],"check local edit format")
    return dev, keys

def write(p,items):
    with Path(p).open("x",encoding="utf-8") as f:
        for row in items:
            print(json.dumps(row,ensure_ascii=False),file=f)

def create(paths,seed,folder):
    dev,refs=validate()
    candidates=[index(p) for p in paths]
    for items in candidates:
        require(dev.keys()==items.keys(),"missing or unexpected candidate IDs")
        require(all(isinstance(row["answer"],str) for row in items.values()),"answers must be strings")
    protocols = {"stop" in row for items in candidates for row in items.values()}
    require(len(protocols)==1, "mixed termination protocols")
    rng=random.Random(seed)
    orders=[0,1]*(len(dev)//2)
    rng.shuffle(orders)
    sheets,backup=[],[]
    for (i,question),k in zip(dev.items(),orders):
        row={**question,**refs[i]}
        for j,side in enumerate("AB"):
            row[side]={"answer":candidates[j^k][i]["answer"],"pass":None,
                       "scores":{key:None for key in DIMS},"evidence":""}
        sheets.append(row)
        stops = [items[i].get("stop") for items in candidates]
        if True in protocols:
            require(all(isinstance(stop,str) and stop for stop in stops), "invalid stop")
        backup.append({"id":i,"A_index":k,"original":row,
                       **({"stops":stops} if True in protocols else {})})
    folder=Path(folder)
    folder.mkdir(exist_ok=False,parents=True)
    write(folder/"review.jsonl",sheets)
    write(folder/"private.jsonl",backup)

def score(sheet,key):
    cases=index(sheet)
    data=index(key)
    dev,_=validate()
    require(dev.keys()==data.keys()==cases.keys(),"invalid ID set")
    tally={"first":0,"second":0,"tie":0,"both_fail":0}
    rates=[0,0]
    dimensions=[dict.fromkeys(DIMS,0) for _ in range(2)]
    regressions=[]
    gains=[]
    for i,row in cases.items():
        hidden=data[i]
        raw=hidden["original"]
        require(all(row[k]==raw[k] for k in ("prompt","must","quality","task")),"review task changed")
        k=hidden["A_index"]
        require(type(k) is int and k in (0,1),"invalid order code")
        pair=[None,None]
        for j,side in enumerate("AB"):
            field=row[side]
            require(field["answer"]==raw[side]["answer"],"answer changed")
            require(type(field["pass"]) is bool,"missing hard decision")
            require(isinstance(field["evidence"],str) and field["evidence"].strip(),"missing rationale")
            if field["pass"]:
                require("stops" not in hidden or hidden["stops"][j^k]=="assistant_end",
                        "incomplete generation cannot pass review")
                require(bool(field["answer"].strip()),"empty answer passed")
                v=field["scores"]
                require(v.keys()==set(DIMS) and all(type(n) is int and n in (0,1,2) for n in v.values()),"score range")
                pair[j^k]=sum(v.values())
                for dim in DIMS:
                    dimensions[j^k][dim]+=v[dim]
                rates[j^k]+=1
            else:
                pair[j^k]=-1
        a,b=pair
        if a>=0>b:
            regressions.append(i)
        if b>=0>a:
            gains.append(i)
        tally["first" if a>b else "second" if b>a else "both_fail" if a<0 else "tie"]+=1
    return {"cases":len(dev),"hard_pass_counts":rates,"outcomes":tally,
            "dimension_totals_with_failures_zeroed":dimensions,
            "hard_regressions":sorted(regressions),"hard_gains":sorted(gains)}

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("check")
    b=sub.add_parser("blind")
    b.add_argument("first")
    b.add_argument("second")
    b.add_argument("folder")
    b.add_argument("--seed",type=int,required=True)
    s=sub.add_parser("score")
    s.add_argument("sheet")
    s.add_argument("key")
    args=p.parse_args()
    if args.action=="check":
        validate()
        print("16 SFT, 8 preference pairs, 8 review prompts checked.")
    elif args.action=="blind":
        create([args.first,args.second],args.seed,args.folder)
    else:
        print(json.dumps(score(args.sheet,args.key)))
if __name__=="__main__":
    main()
