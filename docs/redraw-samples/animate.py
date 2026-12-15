#!/usr/bin/env python3
# Replays a model answer for the README: run as python3 -I animate.py PICTURE ANSWER.svg OUT_DIR TOKENS SECONDS (needs rsvg-convert and Pillow).
"""Replay a model answer in the order it was written: the picture on the left, the SVG drawn as it
streams on the right, the latest SVG source underneath. Usage: animate.py picture.png answer.svg out_dir tokens seconds"""
import os,re,sys,subprocess,io,shutil
from PIL import Image,ImageDraw,ImageFont
pic,svgf,out,tokens,secs=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5])
svg=open(svgf).read()
shutil.rmtree(out,ignore_errors=True); os.makedirs(out)
W,H=1600,912; BG=(24,24,28)
mono=ImageFont.truetype('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf',15)
sans=ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-SemiBold.otf',24)
small=ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Regular.otf',18)
logo=Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','assets','app-icon','si','si-256.png')).resize((44,44))
src=Image.open(pic).convert('RGB'); pw,ph=src.size
# where the picture sits on the model's square canvas (as the app pads it), in viewBox units
vb=[float(x) for x in re.search(r'viewBox="([^"]+)"',svg).group(1).split()]
side=2048
if pw>ph: nw,nh=side,round(ph/pw*side)
else: nw,nh=round(pw/ph*side),side
cx,cy=round((side-nw)/2),round((side-nh)/2)
k=vb[2]/side
crop=(cx*k,cy*k,nw*k,nh*k)
PW,PH=720,560
s=min(PW/pw,PH/ph); dw,dh=round(pw*s),round(ph*s)
left=(60+(PW-dw)//2,110+(PH-dh)//2); right=(820+(PW-dw)//2,110+(PH-dh)//2)
srcimg=src.resize((dw,dh),Image.LANCZOS)
# element ends: after each '/>' or closing tag
ends=sorted(set([m.end() for m in re.finditer(r'/>|</[a-zA-Z]+>',svg)]))
def close(prefix):
    # drop a half-written tag, then close what is still open
    if prefix.rfind('<')>prefix.rfind('>'): prefix=prefix[:prefix.rfind('<')]
    stack=[]
    for m in re.finditer(r'<(/?)([a-zA-Z][\w:-]*)([^>]*?)(/?)>',prefix):
        if m.group(1): 
            if stack and stack[-1]==m.group(2): stack.pop()
        elif not m.group(4) and not m.group(2).startswith('?'): stack.append(m.group(2))
    return prefix+''.join(f'</{t}>' for t in reversed(stack))
def render(prefix):
    body=close(prefix)
    if '<svg' not in body: return None
    body=re.sub(r'viewBox="[^"]+"',f'viewBox="{crop[0]} {crop[1]} {crop[2]} {crop[3]}"',body,count=1)
    body=re.sub(r'\swidth="[^"]+"','',body,count=1); body=re.sub(r'\sheight="[^"]+"','',body,count=1)
    body=body.replace('<svg ',f'<svg width="{dw}" height="{dh}" preserveAspectRatio="none" ',1)
    r=subprocess.run(['rsvg-convert','-f','png'],input=body.encode(),capture_output=True)
    if r.returncode: return None
    return Image.open(io.BytesIO(r.stdout)).convert('RGBA')
def frame(n,prefix,drawing,label):
    im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    im.paste(logo,(60,30),logo); d.text((118,36),'SickustrationEX · AI Redraw with Unlimited-SVG',font=sans,fill=(240,240,240))
    d.text((left[0],left[1]-34) if False else (60,78),'The picture',font=small,fill=(170,170,180))
    d.text((820,78),label,font=small,fill=(255,154,0))
    note=f'Replay of the model\'s real answer on an RTX 5090, in the order it was written ({secs:.0f} s real time, sped up)'
    d.text((60,880),note,font=mono,fill=(120,120,130))
    im.paste(srcimg,left)
    d.rectangle([right[0],right[1],right[0]+dw-1,right[1]+dh-1],fill=(255,255,255))
    if drawing is not None: im.paste(drawing,right,drawing)
    # the last lines written
    lines=[l for l in prefix.split('\n')][-7:]
    d.rectangle([60,690,1540,870],fill=(14,14,17))
    for i,l in enumerate(lines): d.text((76,700+i*23),l[:150],font=mono,fill=(150,220,150) if i==len(lines)-1 else (120,140,130))
    t=round(tokens*len(prefix)/len(svg))
    d.text((1300,664),f'~{t:,} / {tokens:,} tokens',font=small,fill=(170,170,180))
    im.save(os.path.join(out,f'{n:04d}.png'))
n=0; last=None; durs=[]
first_shape=max(svg.find('</defs>')+7 if '</defs>' in svg else 0, min([m.start() for m in re.finditer(r'<(path|rect|circle|ellipse|polygon|polyline|line|text)\b',svg)]))
# the defs: code streams by, nothing to draw yet
for c in range(0,first_shape,max(1,first_shape//6)):
    frame(n,svg[:c],None,'Unlimited-SVG is writing its gradients and patterns…'); durs.append(0.3); n+=1
for e in [x for x in ends if x>first_shape]:
    img=render(svg[:e])
    if img is None: continue
    frame(n,svg[:e],img,'Unlimited-SVG is writing the SVG…'); durs.append(0.12); n+=1; last=img
frame(n,svg,render(svg),f'Done: {tokens:,} tokens, editable vector art'); durs.append(3.5); n+=1
open(os.path.join(out,'durs.txt'),'w').write('\n'.join(map(str,durs)))
print(n,'frames')
