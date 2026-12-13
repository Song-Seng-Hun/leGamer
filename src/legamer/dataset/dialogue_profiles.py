"""Private local language profiles. No network, model or I/O at import."""
from pathlib import Path
import hashlib,json,re

# Templates are deliberately generic; personal character/game notes live locally.
PERSONA={'name':'default','style':'자연스러운 한국어 게임 방송 말투. 짧고 상황에 맞게 말한다.',
         'traits':['친근함','차분한 유머'],'avoid':['없는 사건 지어내기','반복 인사','과도한 독백']}
HINTS={'game_id':'default','summary':'게임별 용어와 규칙을 여기에 추가하세요. 현재 화면 상태를 뜻하지 않습니다.',
       'terms':[]}

def init_profiles(repo_root):
    root=Path(repo_root).resolve()/'private/dialogue_profiles';result=[]
    for sub,name,value in [('personas','default',PERSONA),('games','default',HINTS)]:
        folder=root/sub;folder.mkdir(parents=True,exist_ok=True);p=folder/f'{name}.json'
        if not p.exists():p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        result.append(p)
    return result

def load_profiles(persona_path,hints_path):
    values=[];pins=[]
    for name,path in [('persona',persona_path),('hints',hints_path)]:
        p=Path(path);raw=p.read_bytes()
        if len(raw)>65536:raise ValueError('profile exceeds64KiB')
        v=json.loads(raw)
        if not isinstance(v,dict):raise ValueError('profile must be an object')
        values.append(v);pins.append(dict(kind=name,sha256=hashlib.sha256(raw).hexdigest()))
    persona,hints=values
    if set(persona)!={'name','style','traits','avoid'} or any(not isinstance(persona[k],str) or not persona[k].strip() for k in ('name','style')) or any(not isinstance(persona[k],list) or any(not isinstance(s,str) or not s.strip() for s in persona[k]) for k in ('traits','avoid')):raise ValueError('invalid persona profile')
    if set(hints)!={'game_id','summary','terms'} or any(not isinstance(hints[k],str) or not hints[k].strip() for k in ('game_id','summary')) or not isinstance(hints['terms'],list):raise ValueError('invalid game hints')
    # Optional context_dependent=true keeps every alias of that term pending (see glossary correction).
    # Glossary correction skips the model-output number guard, so no alias may change digit runs.
    for t in hints['terms']:
        if not isinstance(t,dict) or set(t)-{'context_dependent'}!={'canonical','aliases'} or type(t.get('context_dependent',False)) is not bool or not isinstance(t['canonical'],str) or not t['canonical'].strip() or not isinstance(t['aliases'],list) or any(not isinstance(a,str) or not a.strip() or a!=' '.join(a.split()) for a in t['aliases']):raise ValueError('invalid glossary term')
        if any(re.findall(r'\d+(?:[.,]\d+)*',a)!=re.findall(r'\d+(?:[.,]\d+)*',t['canonical']) for a in t['aliases']):raise ValueError('invalid glossary term')
    return dict(persona=persona,hints=hints,pins=pins)
