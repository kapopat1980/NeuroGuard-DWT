
import re,json
def renumber(blocks,refs_old):
    order=[]
    pat=re.compile(r"\[(\d{1,2})\]")
    def visit(s):
        for m in pat.finditer(s):
            n=int(m.group(1))
            if 1<=n<=len(refs_old) and n not in order: order.append(n)
    def walk(x):
        if isinstance(x,str): visit(x)
        elif isinstance(x,list):
            for y in x: walk(y)
    for b in blocks: walk(b)
    missing=[n for n in range(1,len(refs_old)+1) if n not in order]
    assert not missing,missing
    mp={old:i+1 for i,old in enumerate(order)}
    def rep(s): return pat.sub(lambda m: "[%d]"%mp[int(m.group(1))] if int(m.group(1)) in mp else m.group(0),s)
    def conv(x):
        if isinstance(x,str): return rep(x)
        if isinstance(x,list): return [conv(y) for y in x]
        return x
    nb=[conv(b) for b in blocks]
    refs=[refs_old[o-1] for o in order]
    return nb,refs,mp
