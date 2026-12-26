"""Split by semantic key first. No task ID is presented to the decoder."""
import hashlib,json,random,re,string
from pathlib import Path
from modules import item
from variants import EXTRA
from addition import trace

SYMS=string.ascii_uppercase+string.digits
ALT=[
"照着写{}给我|原封不动发回{}吧|能否直接抄出{}呢|请不要改动{}，原样给我",
"{}身上有啥？|{}随身带的是什么？|看看前文，{}拿的是哪样？|{}带的东西叫啥？",
"{}，我订票还漏说了什么？|{}。请追问缺的订票字段|客服还缺哪个订票信息？{}|{}，买票信息缺一项，请指出",
"{}，请判断最后是正面还是负面|{}。最后情绪的极性？|现在心情偏正面还是负面？{}|{}。末尾的情感倾向呢？",
"请写对应的英语短语：{}|{}，英文怎么写|{}翻译成英语给我|我想知道{}的英文说法",
"{}，只说支付数字|请找付款金额，不带单位：{}|{}，实际付费几元？|{}。给出实付的数",
"{}算哪一类？|做个分类，{}是啥类别？|{}要标注为哪类？|按人名地点物品归类，{}属哪类",
"{}的对应值？|查一下，{}等于哪个物品？|{}配的是什么？|根据表格，{}配对的值是？",
"{}的首都是哪座城？|我想知道{}首都叫什么|{}的首都请说一下|请告诉我{}的首都名",
"想想看，{}？|从中推断，{}？|按身高关系，{}一点？|已知{}，请写人名",
"请帮忙求和：{}|{}的和是多少？|算出{}给我|{}，求它的和",
"{}。属于五言还是七言？|按句长判断：{}|{}。请说是几言|判断诗句字数类型：{}",
"{}谁有这个数据？|{}，甲乙谁提到了？都没提答无|{}是哪方说的？|帮忙查证，{}的出处是？",
"{}换为被动句。|请用被字来重写{}|{}改写为被字句。|把下面的话改成被动语态：{}",
"{}。首首尾合并命名。|用各词第一第一第二字组合：{}|{}，首字首字末字拼成名字|按首首尾拼出名字：{}",
"{}，按name再age转为紧凑JSON|生成含name及age的JSON：{}|{}，写成JSON对象，字段name和age|把{}转成name、age两个字段的JSON",
"劳驾{}。|我想让你{}|现在麻烦{}吧|照要求{}即可",
"{}，先后顺序为何？|写出执行次序，{}|请把代号按依赖排列：{}|{}，按次序列代号",
"{}，写对应接口调用|用函数表示以下请求：{}|{}用哪个工具？列参数|输出一条调用表达式：{}",
"求这条Python语句的输出：{}|{}打印出的字符串？|{}，给出屏幕上的结果|只回复运行得到的内容：{}",
"{}我更改后的偏好是什么？|{}现在我爱什么颜色？|{}还记得我最后选的颜色吗？|{}请说我更新后的颜色",
"{}。无误答对，有误还原。|比较一下，相同说对否则改回：{}|{}，无错写对，有错写原文|{}。一样答对，不同请订正。",
"请把{}开头四位换为星号|{}，保留最后两位其余用*|{}，只显示尾号两位，前面用星号|遮挡编号前四位，每位一个*：{}"
]
OPS=["复制","倒序","提取数字","提取字母","转小写","取首字符","取末字符","统计字符数","数字脱敏","提取数字再倒序"]
def answers(s):
    digits=''.join(x for x in s if x.isdigit())
    return [s,s[::-1],digits,''.join(x for x in s if x.isalpha()),s.lower(),s[0],s[-1],str(len(s)),re.sub('[0-9]','*',s),digits[::-1]]

def row(t,q,a,g="train",level=2,**kw):
    return dict(t=t,q=q,a=str(a),g=g,level=level,**kw)

def dump(path,rows):
    with path.open('x',encoding="utf8") as f:
        for x in rows:print(json.dumps(x,ensure_ascii=False,separators=(',',':')),file=f)

def data(root):
    root.mkdir(parents=True)
    rng=random.Random(26373)
    train=[];test=[];seen={"ABC","ADC","ABC123","ABC123456"}
    def new(n,mixed=False):
        for _ in range(5000):
            s=''.join(rng.choices(SYMS,k=n))
            if s in seen or "ADC" in s or "ABC123" in s:continue
            if mixed and (s.isdigit() or s.isalpha() or s[0]==s[-1]):continue
            seen.add(s);return s
        raise ValueError(n)
    # Reserve length/operation probes before building the training data.
    for n in (9,16,32,64):
        for i in range(12):
            s=new(n)
            test.append(row(1,f"复制{s}给我",s,f"copy{n}"))
            if n<64:test.append(row(17,f"倒序：{s}",s[::-1],f"reverse{n}"))
    for n in (3,4,5,6,8,12):
        for i in range(24):
            a,b=rng.sample(range(10**(n-1),10**n),2)
            test.append(row(11,f"计算{a}+{b}",a+b,f"add{n}",trace=trace(a,b)))
    for n in (8,16,32,64):
        for i in range(8):
            pairs=list(zip(rng.sample(range(10,100),n),rng.sample(range(10,100),n)))
            key,ans=pairs[[0,n//2,n-1,i%n][i%4]]
            body='；'.join(f'{a}={b}' for a,b in pairs)
            test.append(row(8,f'{body}。{key}=?',ans,f"records{n}"))
    for i in range(32):
        s="ABC123" if not i else new(3+i%6,True)
        for j,(verb,a) in enumerate(zip(OPS,answers(s))):
            test.append(row(17,verb+"："+s,a,"switch",op=j,pair=i))
            test.append(row(17,f"例子不处理「ZZ9」，只需{verb}「{s}」。",a,"noise",op=j,pair=i))
        for n,(q,a) in enumerate([
            ("倒序再转小写",s[::-1].lower()),
            ("提取字母再倒序再转小写",answers(s)[3][::-1].lower()),
            ("提取字母再倒序再转小写再取首字符",answers(s)[3][-1].lower()),
            ("提取字母再倒序再转小写再取首字符再转大写",answers(s)[3][-1])],2):
            test.append(row(17,f"{q}：{s}",a,f"compose{n}",pair=i))
    for s in ('ADC','ABC123456'):
        for q in ('复制{}给我','复制{}给的我'):test.append(row(1,q.format(s),s,"user"))
    levels=[0,2,2,1,2,1,1,3,2,3,3,1,3,3,3,3,3,3,3,3,3,3,1]
    for t in range(1,24):
        keys=set()
        idx=0
        while idx<336:
            templates,body,ans,key=item(t,rng,rng.randint(2,6))
            if t==1:
                body=ans=key=new(rng.randint(2,8))
                templates=["复制{}给我","把{}复制给我","请原样抄写{}。","请把{}照原样发给我","不要修改{}，抄下来"]
            if t==11:
                a,b=map(int,body.split('+'));key=tuple(sorted((a,b)))
            if t in (17,20,22):
                value=re.search("[A-Z]+",body).group()
                if value in seen or "ADC" in value:continue
                seen.add(value)
            if key in keys:continue
            keys.add(key)
            forms=templates[:-1]+EXTRA[t-1]
            q=rng.choice(forms).format(body)
            kw=dict(trace=trace(a,b)) if t==11 else {}
            rec=row(t,q,ans,level=levels[t-1],**kw)
            if idx<64:
                test.append({**rec,"g":"same","i":idx})
                test.append({**rec,"q":ALT[t-1].split('|')[idx%4].format(body),"g":"rewrite","i":idx,"template":idx%4})
            elif idx<80:test.append({**rec,"g":"dev"})
            else:train.append(rec)
            idx+=1
    for s in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        train.append(row(1,f"复制{s}给我",s,level=0))
    train.append(row(1,"复制ABC给我","ABC",level=0))
    for a in range(10):
        for b in range(10):
            train.append(row(11,f"计算{a}+{b}",a+b,level=1,trace=trace(a,b)))
    for j in range(128):
        pairs=list(zip(rng.sample(range(10,100),2+j%5),rng.sample(range(10,100),2+j%5)))
        k,v=rng.choice(pairs)
        train.append(row(8,'；'.join(f'{a}={b}' for a,b in pairs)+f'。{k}=?',v,level=2))
    # Paired and unpaired arms have identical operation counts and prompt frames.
    for i in range(80):
        s=new(3+i%6,True)
        for j,verb in enumerate(OPS):
            alt=new(len(s),True)
            frame=rng.choice(["{}：{}","请{}：{}","{}「{}」","只{}：{}"])
            train.append(row(17,frame.format(verb,alt),answers(alt)[j],level=(0 if j in (0,5,6) else 3 if j==9 else 2),
                             paired_q=frame.format(verb,s),paired_a=answers(s)[j],op=j,pair=i))
    for u in range(10):
        for v in range(10):
            for c in range(2):
                train.append(row(11,f"列式{u}+{v}+{c}",f"{u}+{v}+{c}={u+v+c:02};",level=0,primitive=True))
    for paired in [True,False]:
        qs=[r.get("paired_q",r['q']) if paired else r["q"] for r in train]
        ts=[r["q"] for r in test]
        assert not set(qs)&set(ts),set(qs)&set(ts)
        assert len(qs)==len(set(qs)) and len(ts)==len(set(ts)),(len(qs)-len(set(qs)),len(ts)-len(set(ts)))
    dump(root/"train.jsonl",train);dump(root/"held.jsonl",test)
    print(len(train),len(test),flush=True)
if __name__=="__main__":
    import sys
    data(Path(sys.argv[1]))
