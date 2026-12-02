"""Deterministic torch-free visual probes. Labels are separate from observations.

Source pixel UV uses x/(W-1). Crop boxes use integer [left,top,width,height].
Splits have disjoint RNG seeds AND object layout families; no real desktop data.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOKENS = ('A1','B2','C3','D4','E5','F6','G7','H8')
COLORS = ((220,65,65),(65,185,90),(65,110,225),(220,180,55),(180,70,210),(50,190,195))
FONT_SIZES = (12,18,24,36,48,64)
SPLITS = {'train':(110000,0),'dev':(220000,1),'test':(330000,2)}


def roi_box(cursor, size=256, source_size=512):
    if size < 1 or size > source_size or source_size < 2:
        raise ValueError('invalid crop/source size')
    u,v = cursor
    if not np.isfinite([u,v]).all() or not (0<=u<=1 and 0<=v<=1):
        raise ValueError('cursor must be finite UV')
    left = max(0,min(source_size-size,round(u*(source_size-1)-(size-1)/2)))
    top = max(0,min(source_size-size,round(v*(source_size-1)-(size-1)/2)))
    return (left,top,size,size)


def crop_uv_to_source(uv, box, source_size=512):
    """Pixel endpoint UV -> source endpoint UV (not resampler cell-edge UV)."""
    x,y,w,h=box
    return ((x+uv[0]*(w-1))/(source_size-1),(y+uv[1]*(h-1))/(source_size-1))


def source_uv_to_crop(uv, box, source_size=512):
    x,y,w,h=box
    if w<2 or h<2:raise ValueError('roundtrip requires crop extent >=2')
    return ((uv[0]*(source_size-1)-x)/(w-1),(uv[1]*(source_size-1)-y)/(h-1))


@dataclass
class VisionCase:
    previous: np.ndarray
    current: np.ndarray
    query: np.ndarray
    labels: dict
    seed: int
    layout: int


def make_case(split, index, *, font_path):
    if split not in SPLITS or not isinstance(index,int) or not 0<=index<100000:
        raise ValueError('invalid split/index')
    seed0,layout=SPLITS[split]; seed=seed0+index
    rng=np.random.default_rng(seed)
    task=index%4; size_group=(index//4)%6
    background=tuple(int(x) for x in rng.integers(20,65,3))
    image=Image.new('RGB',(512,512),background);draw=ImageDraw.Draw(image)
    # Different train/dev/test lattice families, jitter and continuous positions.
    centers=[]
    for j in range(6):
        if layout==0:cx,cy=85+(j%3)*170,125+(j//3)*260
        elif layout==1:cx,cy=125+(j//3)*260,85+(j%3)*170
        else:cx,cy=256+180*np.cos(j*np.pi/3+.25),256+180*np.sin(j*np.pi/3+.25)
        centers.append((int(np.clip(cx+rng.integers(-25,26),50,460)),int(np.clip(cy+rng.integers(-25,26),50,460))))
    centers=[centers[j] for j in rng.permutation(6)]
    order=rng.permutation(18)[:6] # unique color+shape reference pairs
    objects=[]
    for j,code in enumerate(order):
        color=int(code//3);shape=int(code%3);active=int(rng.integers(2))
        extent=int((12,18,24,36,52,72)[size_group] if j==0 else rng.integers(14,45))
        cx,cy=centers[j];box=(cx-extent//2,cy-extent//2,cx+extent//2,cy+extent//2)
        rgb=COLORS[color] if active else tuple(int(c*.5) for c in COLORS[color])
        if shape==0:draw.rectangle(box,fill=rgb)
        elif shape==1:draw.ellipse(box,fill=rgb)
        else:draw.polygon([(cx,box[1]),(box[2],box[3]),(box[0],box[3])],fill=rgb)
        objects.append((box,color,shape,active,extent))
    previous=image.copy();cx,cy=centers[0]
    # Public attention point has bounded error; not an exact target coordinate.
    cursor=np.clip((np.array([cx,cy])+rng.integers(-50,51,2))/511,0,1)
    q=np.zeros(15,np.float32);q[task]=1
    bbox=objects[0][0];color,shape,active=objects[0][1:4]
    text_label=int(rng.integers(len(TOKENS)));font_size=FONT_SIZES[size_group]
    ink_height=0
    if task==0:
        q[4+color]=1;q[10+shape]=1
        cursor=rng.uniform(0,1,2) # localization has no target-position oracle
    elif task==1:
        font=ImageFont.truetype(str(font_path),font_size)
        bounds=font.getbbox(TOKENS[text_label]);ink_height=bounds[3]-bounds[1]
        # Text placed at a separate field; no colored target behind the glyphs.
        cx=int(rng.integers(100,400));cy=int(rng.integers(80,430))
        image=Image.new('RGB',(512,512),background);draw=ImageDraw.Draw(image)
        for j in range(4):
            x=int(rng.integers(0,450));y=int(rng.integers(0,450))
            draw.rectangle((x,y,x+40,y+20),outline=(80,85,90))
        width=bounds[2]-bounds[0]
        draw.text((cx-width/2-bounds[0],cy-ink_height/2-bounds[1]),TOKENS[text_label],font=font,fill=(235,235,230))
        previous=image.copy()
        cursor=np.clip((np.array([cx,cy])+rng.integers(-35,36,2))/511,0,1)
        bbox=(cx-width/2,cy-ink_height/2,cx+width/2,cy+ink_height/2)
    elif task==3:
        # One object changes position; old pixels are restored to the background.
        draw.rectangle(bbox,fill=background)
        dx,dy=(rng.choice((-1,1))*rng.integers(18,45) for _ in range(2))
        tile=previous.crop(bbox)
        cx=int(np.clip(cx+dx,50,460));cy=int(np.clip(cy+dy,50,460))
        x=cx-tile.width//2;y=cy-tile.height//2
        image.paste(tile,(x,y));bbox=(x,y,x+tile.width,y+tile.height)
        cursor=rng.uniform(0,1,2)
    q[-2:]=cursor
    return VisionCase(np.asarray(previous).copy(),np.asarray(image).copy(),q,
        dict(task=task,xy=[cx/511,cy/511],color=color,shape=shape,state=active,
             text=text_label,font_size=font_size,ink_height=ink_height,size_group=size_group,
             target_extent=objects[0][-1],bbox=list(bbox)),seed,layout)


def case_views(case):
    """Both global resize and source-native ROI, with a shared public crop box."""
    box=roi_box(case.query[-2:]);x,y,w,h=box
    raw=np.stack([case.previous,case.current])
    global256=np.stack([np.asarray(Image.fromarray(im).resize((256,256),Image.Resampling.BILINEAR)) for im in raw])
    roi=raw[:,y:y+h,x:x+w].copy()
    return raw,global256,roi,box
