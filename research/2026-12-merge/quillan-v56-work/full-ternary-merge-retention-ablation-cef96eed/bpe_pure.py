import json,sys
sys.path.insert(0,'/tmp/tok')
import regex
PAT=r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
# bytelevel alphabet
bs=list(range(ord('!'),ord('~')+1))+list(range(ord('¡'),ord('¬')+1))+list(range(ord('®'),ord('ÿ')+1))
cs=bs[:]; n=0
for b in range(256):
 if b not in bs: bs.append(b); cs.append(256+n); n+=1
byte_enc={b:chr(c) for b,c in zip(bs,cs)}; byte_dec={v:k for k,v in byte_enc.items()}
class BPE:
 def __init__(self,path):
  d=json.load(open(path)); self.vocab=d['model']['vocab']; self.inv={v:k for k,v in self.vocab.items()}
  self.ranks={tuple(m):i for i,m in enumerate(d['model']['merges'])}
  self.added=sorted(d['added_tokens'],key=lambda x:-len(x['content']))
  for a in self.added: self.inv[a['id']]=a['content']
  self.cache={}
 def bpe(self,word):
  if word in self.cache: return self.cache[word]
  parts=list(word)
  while len(parts)>1:
   pairs=[(self.ranks.get((parts[i],parts[i+1]),10**9),i) for i in range(len(parts)-1)]
   rank,i=min(pairs)
   if rank==10**9: break
   parts=parts[:i]+[parts[i]+parts[i+1]]+parts[i+2:]
  self.cache[word]=parts; return parts
 def encode(self,text):
  # split added tokens (longest first, non-special included as in file)
  segs=[(text,None)]
  for a in self.added:
   c=a['content']
   if not c: continue
   new=[]
   for s,tid in segs:
    if tid is not None or c not in s: new.append((s,tid)); continue
    pieces=s.split(c)
    for j,p in enumerate(pieces):
     if j: new.append((c,a['id']))
     if p: new.append((p,None))
   segs=new
  ids=[]
  for s,tid in segs:
   if tid is not None: ids.append(tid); continue
   for m in regex.finditer(PAT,s):
    w=''.join(byte_enc[b] for b in m.group().encode())
    for tok in self.bpe(w): ids.append(self.vocab[tok])
  return ids
 def decode(self,ids):
  out=[]
  for i in ids:
   tok=self.inv[i]
   if all(ch in byte_dec for ch in tok): out.append(bytes(byte_dec[ch] for ch in tok))
   else: out.append(tok.encode())
  return b''.join(out).decode(errors='replace')
if __name__=='__main__':
 sys.path.insert(0,'/tmp/tok021')
 from tokenizers import Tokenizer
 rec=json.load(open('donor-geometry-eval-records.json'))
 ood=[json.loads(l) for l in open('ood-50-2026-12-20.jsonl')]
 texts=[r['_text'] for v in rec.values() for r in v]+[r['prompt'] for r in ood]
 for p in ['union-tokenizer.json','mini_ckpt/tokenizer.json']:
  b=BPE(p); lib=Tokenizer.from_file(p); bad=diff=0
  for t in texts:
   ids=b.encode(t)
   if b.decode(ids)!=t: bad+=1; print(p,'roundtrip bad',t[:50])
   if ids!=lib.encode(t).ids: diff+=1; print(p,'id diff vs lib',len(ids),len(lib.encode(t).ids))
  print(p,'bad',bad,'diff_texts',diff,'vocab_ids',len(b.inv),max(b.inv))
