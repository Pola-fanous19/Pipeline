"""Precision HUD reference layout rendered directly on the camera frame."""

from __future__ import annotations

import time
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .main import Detection
from .engine import EngineOutput, PerceptionSnapshot, TaskStatus

INK = (28, 23, 18)
AMBER = (65, 185, 255)
CYAN = (240, 228, 92)
WHITE = (247, 246, 242)
MUTED = (186, 185, 178)
GREEN = (154, 221, 116)
EDGE = (124, 125, 116)
LABELS = {"cpu": "CPU", "ram": "RAM", "storage": "Storage", "gpu": "GPU"}
PHYSICAL = {"cpu": 1, "gpu": 2, "ram": 3, "storage": 4}
EMPTY = {"cpu": 6, "gpu": 8, "ram": 10, "storage": 12}
ORDER = ("install_cpu", "install_ram", "install_storage", "install_gpu")


class SonderVisualizer:
    """Draw only the active source and target, preserving the full camera frame."""

    def __init__(self):
        self.started_at = time.perf_counter()
        self.reset()
        font_dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                     Path('/usr/share/fonts/truetype/dejavu')]
        self.font_regular = next((str(p / name) for p in font_dirs
                                  for name in ('segoeui.ttf', 'DejaVuSans.ttf')
                                  if (p / name).exists()), None)
        self.font_bold = next((str(p / name) for p in font_dirs
                               for name in ('segoeuib.ttf', 'DejaVuSans-Bold.ttf')
                               if (p / name).exists()), self.font_regular)

    def render(
        self, frame: Any, detections: Iterable[Detection], snapshot: PerceptionSnapshot,
        decision: EngineOutput, fps: float, *, backend: str | None = None,
        now: float | None = None,
    ) -> Any:
        image = frame.copy()
        height, width = image.shape[:2]
        if height < 1 or width < 1:
            return image
        self.scale = max(0.26, min(width / 1280, height / 800))
        self.margin = max(8, int(20 * self.scale))
        self._performance_badge(image, fps, backend)
        detections = tuple(detections)
        operation = decision.selected_operation
        component = next((key for key in LABELS if operation.operation_id == f"install_{key}"), None)
        target = self._target(detections, snapshot, decision, component)
        component_observation = snapshot.components.get(component) if component else None
        source_threshold = (
            component_observation.attributes.get("state_min_confidence", .5)
            if component_observation else .5
        )
        source = max(
            (item for item in detections if component and item.class_id == PHYSICAL[component]
             and item.confidence >= source_threshold),
            key=lambda item: item.confidence, default=None,
        )
        timestamp = time.perf_counter() if now is None else now
        board_seen = any(item.class_id == 0 and item.confidence >= source_threshold
                         for item in detections)
        if snapshot.snapshot_id != self._last_snapshot:
            self._board_votes = self._board_votes + 1 if board_seen else 0
            self._last_snapshot = snapshot.snapshot_id
        complete = bool(decision.task_states) and all(
            state.status == TaskStatus.COMPLETED for state in decision.task_states.values()
        )
        if not board_seen or self._board_votes < 2 or (not complete and (target is None or component is None)):
            self._active_key = None
            self._source_key = None
            return image
        key = ("complete", ()) if complete else (operation.operation_id, operation.target_region_ids)
        if key != self._active_key:
            self._active_key = key
            self._entered_at = timestamp
        elapsed = max(0.0, timestamp - self._entered_at)
        self._animation_time = timestamp
        source_key = component if source else None
        if source_key != self._source_key:
            self._source_key = source_key
            self._source_entered_at = timestamp
        source_alpha = self._ease(timestamp-self._source_entered_at, 0, .35)
        def boxes(layer):
            if target:
                self._bbox(layer, target, AMBER)
        self._animated_layer(image, boxes, self._ease(elapsed, 0, .35))
        if source:
            self._animated_layer(image, lambda layer: self._bbox(layer, source, CYAN),
                                 min(source_alpha, self._ease(elapsed, 0, .35)))
        self._animated_layer(
            image, lambda layer: self._precision_card(layer, decision, component, source),
            self._ease(elapsed, .15, .45), dy=round((1-self._ease(elapsed,.15,.45))*18*self.scale),
        )
        self._animated_layer(
            image, lambda layer: self._precision_progress(layer, decision),
            self._ease(elapsed, .30, .50), dy=round((1-self._ease(elapsed,.30,.50))*22*self.scale),
        )
        if source:
            self._animated_layer(
                image, lambda layer: self._source_tag(layer, source, component),
                min(source_alpha, self._ease(elapsed,.35,.35)),
            )
            self._animated_layer(
                image, lambda layer: self._arrow(layer, source, target),
                min(source_alpha, self._ease(elapsed,.45,.40)),
            )
        return image

    def _performance_badge(self, image, fps, backend):
        s = self.scale
        x, y = self.margin, self.margin
        text = f"{max(0.0, fps):.1f} FPS"
        width = round((self._measure(text, .48, True) + 24 * s))
        height = max(24, round(30 * s))
        self._glass(image, (x, y, x + width, y + height), EDGE)
        self._text(image, text, x + round(12 * s), y + round(20 * s), WHITE, .48, 2)
    def reset(self) -> None:
        """Restart acquisition and entrance animations for a new camera session."""
        self._last_snapshot = None
        self._board_votes = 0
        self._active_key = None
        self._entered_at = 0.0
        self._source_key = None
        self._source_entered_at = 0.0
        self._animation_time = self.started_at

    @staticmethod
    def _ease(elapsed: float, delay: float, duration: float) -> float:
        progress = max(0.0, min(1.0, (elapsed-delay)/duration))
        return 1-(1-progress)**3

    @staticmethod
    def _animated_layer(image, draw, alpha, dy=0):
        if alpha <= 0:
            return
        if alpha >= 1 and dy == 0:
            draw(image)
            return
        layer = image.copy()
        draw(layer)
        if dy:
            delta = layer.astype(np.float32)-image.astype(np.float32)
            delta = cv2.warpAffine(delta, np.float32([[1,0,0],[0,1,dy]]),
                                   (image.shape[1],image.shape[0]), borderValue=0)
            image[:] = np.clip(image.astype(np.float32)+delta*alpha,0,255).astype(np.uint8)
        else:
            cv2.addWeighted(layer,alpha,image,1-alpha,0,image)

    @staticmethod
    def _box(item: Detection) -> tuple[int, int, int, int]:
        return tuple(int(round(value)) for value in item.bbox_xyxy)

    @staticmethod
    def _target(detections, snapshot, decision, component):
        if component is None or not decision.selected_operation.target_region_ids:
            return None
        region = snapshot.regions.get(decision.selected_operation.target_region_ids[0])
        box = region.attributes.get("bbox_xyxy") if region else None
        if box is None:
            return None
        candidates = [item for item in detections if item.class_id == EMPTY[component]]
        chosen = min(candidates, key=lambda item: sum(abs(a-b) for a,b in zip(item.bbox_xyxy, box)),
                     default=None)
        # Require the exact region selected by the task engine.
        return chosen if chosen and max(abs(a-b) for a,b in zip(chosen.bbox_xyxy, box)) < 2 else None

    def _bbox(self,image,item,color):
        x1,y1,x2,y2=self._box(item); s=self.scale
        # A subtle tint makes the complete selected bbox readable, including its interior.
        height,width=image.shape[:2]
        left,top=max(0,x1),max(0,y1)
        right,bottom=min(width,x2+1),min(height,y2+1)
        if right>left and bottom>top:
            roi=image[top:bottom,left:right]
            opacity=.14 if color==AMBER else .10
            roi[:]=np.clip(roi*(1-opacity)+np.array(color)*opacity,0,255).astype(np.uint8)
        mask=np.zeros(image.shape[:2],np.uint8)
        if color==CYAN:
            cv2.rectangle(mask,(x1,y1),(x2,y2),255,max(1,round(2*s)),cv2.LINE_AA)
        arm=max(5,min(round(26*s),(x2-x1)//3,(y2-y1)//3))
        for x,y,dx,dy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
            cv2.line(mask,(x,y),(x+dx*arm,y),255,max(2,round(4*s)),cv2.LINE_AA)
            cv2.line(mask,(x,y),(x,y+dy*arm),255,max(2,round(4*s)),cv2.LINE_AA)
        self._glow(image,mask,color)
        if color==AMBER:
            layer=image.copy()
            cv2.rectangle(layer,(x1,y1),(x2,y2),color,max(1,round(s)),cv2.LINE_AA)
            cv2.addWeighted(layer,.22,image,.78,0,image)

    def _arrow(self, image, source, target):
        s=self.scale
        a,b=self._box(source),self._box(target)
        start=np.array([(a[0]+a[2])/2,(a[1]+a[3])/2],float)
        end=np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],float)
        distance=np.linalg.norm(end-start)
        if distance<20: return
        control=(start+end)/2+np.array([0,-min(160*s,distance*.26)])
        points=np.array([(1-t)**2*start+2*(1-t)*t*control+t*t*end
                         for t in np.linspace(0,1,240)])
        lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        mask=np.zeros(image.shape[:2],np.uint8)
        phase=((self._animation_time-self.started_at)*18*s)%(24*s)
        for i in range(1,len(points)):
            if (lengths[i]+phase)%(24*s)<15*s:
                cv2.line(mask,tuple(points[i-1].astype(int)),tuple(points[i].astype(int)),255,
                         max(1,round(4*s)),cv2.LINE_AA)
        direction=points[-1]-points[-8]; direction/=max(np.linalg.norm(direction),1)
        normal=np.array([-direction[1],direction[0]])
        head=np.array([end,end-direction*29*s+normal*13*s,
                       end-direction*23*s,end-direction*29*s-normal*13*s],np.int32)
        cv2.fillPoly(mask,[head],255,cv2.LINE_AA)
        self._glow(image,mask,AMBER)

    @staticmethod
    def _glow(image,mask,color):
        sigma = max(1, image.shape[1] / 420)
        x, y, width, height = cv2.boundingRect(mask)
        if width == 0:
            return
        padding = int(np.ceil(4 * sigma)) + 1
        region = np.s_[max(0, y-padding):y+height+padding, max(0, x-padding):x+width+padding]
        image, mask = image[region], mask[region]
        blur=cv2.GaussianBlur(mask,(0,0),sigma)
        alpha=(blur.astype(np.float32)/255*.55)[...,None]
        image[:]=np.clip(image*(1-alpha)+np.array(color)*alpha,0,255).astype(np.uint8)
        alpha=(mask.astype(np.float32)/255)[...,None]
        image[:]=(image*(1-alpha)+np.array(color)*alpha).astype(np.uint8)

    @staticmethod
    def _next(decision):
        active=decision.selected_operation.operation_id
        if active in ORDER:
            for key in ORDER[ORDER.index(active)+1:]:
                state=decision.task_states.get(key)
                if state and state.status!=TaskStatus.COMPLETED:
                    return LABELS[key.removeprefix('install_')]
        return 'Done' if decision.task_states and all(v.status==TaskStatus.COMPLETED for v in decision.task_states.values()) else '--'

    def _precision_card(self,image,decision,component,source):
        s=self.scale; h,w=image.shape[:2]
        bw,bh=430*s,198*s; x=w-bw-30*s; y=h-308*s
        self._glass(image,(x,y,x+bw,y+bh),EDGE)
        cv2.line(image,(round(x),round(y+25*s)),(round(x),round(y+bh-25*s)),AMBER,max(1,round(s)),cv2.LINE_AA)
        active=decision.selected_operation.operation_id
        done=bool(decision.task_states) and all(v.status==TaskStatus.COMPLETED for v in decision.task_states.values())
        step=ORDER.index(active)+1 if active in ORDER else 4 if done else 0
        self._text(image,f'{step:02d} / 04',x+32*s,y+47*s,AMBER,.90,2)
        title=decision.selected_operation.title or ('Assembly complete' if done else 'Scanning the board')
        size=1.46
        while size>.65 and self._measure(title,size,True)>bw-64*s: size-=.04
        self._text(image,title,x+32*s,y+103*s,WHITE,size,2)
        cv2.line(image,(round(x+32*s),round(y+129*s)),(round(x+bw-32*s),round(y+129*s)),EDGE,max(1,round(s)),cv2.LINE_AA)
        text=f'Next: {self._next(decision)}'
        self._text(image,text,x+35*s,y+171*s,WHITE,.78)
        cx=x+35*s+self._measure(text,.78)+22*s
        for off in (0,11):
            pts=np.array([[cx+off*s,y+155*s],[cx+(off+8)*s,y+163*s],[cx+off*s,y+171*s]],np.int32)
            cv2.polylines(image,[pts],False,AMBER,max(1,round(3*s)),cv2.LINE_AA)
        if component and source is None:
            self._text(image,f'Bring the {LABELS[component]} into view',x+8*s,y+bh+25*s,MUTED,.46)

    def _precision_progress(self,image,decision):
        s=self.scale; h,w=image.shape[:2]
        total=830*s; x=(w-total)/2; y=h-84*s; bh=48*s; sw=total/4
        for i,task_id in enumerate(ORDER):
            state=decision.task_states.get(task_id)
            active=decision.selected_operation.operation_id==task_id
            done=state and state.status==TaskStatus.COMPLETED
            color=AMBER if active else GREEN if done else EDGE
            xx=x+i*sw
            pts=[(xx,y),(xx+sw-16*s,y),(xx+sw,y+bh/2),(xx+sw-16*s,y+bh),(xx,y+bh)]
            if i: pts.append((xx+16*s,y+bh/2))
            polygon=np.array(pts,np.int32)
            overlay=image.copy()
            cv2.fillPoly(overlay,[polygon],(25,29,40) if active else INK,cv2.LINE_AA)
            cv2.addWeighted(overlay,.86,image,.14,0,image)
            cv2.polylines(image,[polygon],True,color,max(1,round(2*s)),cv2.LINE_AA)
            self._text(image,f'{i+1:02d}',xx+44*s,y+31*s,AMBER if active else WHITE,.66,2)
            self._text(image,LABELS[task_id.removeprefix('install_')].upper(),xx+92*s,y+31*s,WHITE,.64)

    def _source_tag(self,image,source,component):
        s=self.scale; h,w=image.shape[:2]; x1,y1,x2,y2=self._box(source)
        text=f'{LABELS[component]} detected'; bw=self._measure(text,.64)+69*s; bh=43*s
        x=max(self.margin,min((x1+x2-bw)/2,w-self.margin-bw)); y=max(94*s,y1-78*s)
        if y+bh>y1: y=min(h-150*s,y2+24*s)
        self._glass(image,(x,y,x+bw,y+bh),CYAN)
        cx,cy=x+28*s,y+21*s
        cv2.rectangle(image,(round(cx-9*s),round(cy-9*s)),(round(cx+9*s),round(cy+9*s)),CYAN,max(1,round(s)),cv2.LINE_AA)
        for off in (-6,-2,2,6):
            for sign in (-1,1):
                cv2.line(image,(round(cx+off*s),round(cy+sign*12*s)),(round(cx+off*s),round(cy+sign*16*s)),CYAN,1,cv2.LINE_AA)
                cv2.line(image,(round(cx+sign*12*s),round(cy+off*s)),(round(cx+sign*16*s),round(cy+off*s)),CYAN,1,cv2.LINE_AA)
        self._text(image,text,x+61*s,y+29*s,WHITE,.64)
        start=(round(x+bw*.32),round(y+bh if y<y1 else y))
        end=(round((x1+x2)/2),round(y1 if y<y1 else y2))
        cv2.line(image,start,end,CYAN,max(1,round(s)),cv2.LINE_AA)
        cv2.circle(image,end,max(2,round(3*s)),CYAN,-1,cv2.LINE_AA)

    def _glass(self,image,rect,border):
        h,w=image.shape[:2]
        x1,y1,x2,y2=map(int,rect)
        x1=max(0,x1); y1=max(0,y1); x2=min(w,x2); y2=min(h,y2)
        if x2<=x1 or y2<=y1: return
        radius=max(4,int(17*self.scale))
        mask=self._rounded_mask(x2-x1,y2-y1,radius)
        # Soft shadow in a local region, with smoothly antialiased rounded edges.
        pad=max(5,int(12*self.scale))
        ax,ay=max(0,x1-pad),max(0,y1-pad)
        bx,by=min(w,x2+pad),min(h,y2+pad)
        shadow=np.zeros((by-ay,bx-ax),np.uint8)
        shadow[y1-ay:y2-ay,x1-ax:x2-ax]=mask
        shadow=cv2.GaussianBlur(shadow,(0,0),max(1,4*self.scale))
        shade=(shadow.astype(np.float32)/255*.24)[...,None]
        background=image[ay:by,ax:bx]
        background[:]=(background*(1-shade)).astype(np.uint8)
        roi=image[y1:y2,x1:x2]
        blurred=cv2.GaussianBlur(roi,(0,0),max(1,5*self.scale))
        fill=np.empty_like(roi); fill[:]=INK
        glass=cv2.addWeighted(blurred,.16,fill,.84,0)
        sheen=np.linspace(11,0,glass.shape[0],dtype=np.float32)[:,None,None]
        glass=np.clip(glass.astype(np.float32)+sheen,0,255)
        alpha=(mask.astype(np.float32)/255)[...,None]
        roi[:]=(glass*alpha+roi*(1-alpha)).astype(np.uint8)
        rim=mask.astype(np.float32)-cv2.erode(mask,np.ones((3,3),np.uint8)).astype(np.float32)
        rim=(rim/255*.6)[...,None]
        roi[:]=(roi*(1-rim)+np.array(border)*rim).astype(np.uint8)

    @staticmethod
    @lru_cache(maxsize=64)
    def _rounded_mask(width,height,radius):
        mask=Image.new('L',(width*3,height*3))
        ImageDraw.Draw(mask).rounded_rectangle((0,0,width*3-1,height*3-1),radius=radius*3,fill=255)
        return np.asarray(mask.resize((width,height),Image.Resampling.LANCZOS)).copy()

    @lru_cache(maxsize=64)
    def _font(self,pixels,bold=False):
        path=self.font_bold if bold else self.font_regular
        return ImageFont.truetype(path,pixels) if path else ImageFont.load_default()

    def _measure(self,text,size,bold=False):
        font=self._font(max(8,int(size*self.scale*30)),bold)
        return font.getlength(text)

    @lru_cache(maxsize=384)
    def _glyph(self,text,pixels,bold):
        font=self._font(pixels*2,bold)
        left,top,right,bottom=font.getbbox(text,anchor='ls')
        mask=Image.new('L',(max(1,right-left+4),max(1,bottom-top+4)))
        ImageDraw.Draw(mask).text((2-left,2-top),text,font=font,fill=255,anchor='ls')
        width=max(1,round(mask.width/2)); height=max(1,round(mask.height/2))
        mask=mask.resize((width,height),Image.Resampling.LANCZOS)
        return np.asarray(mask).copy(),int(left/2)-1,int(top/2)-1

    def _text(self,image,text,x,y,color,size,thickness=1):
        mask,dx,dy=self._glyph(text,max(8,int(size*self.scale*30)),thickness>1)
        x,y=int(x)+dx,int(y)+dy
        h,w=mask.shape
        x1,y1=max(0,x),max(0,y)
        x2,y2=min(image.shape[1],x+w),min(image.shape[0],y+h)
        if x2<=x1 or y2<=y1: return
        alpha=(mask[y1-y:y2-y,x1-x:x2-x].astype(np.float32)/255)[...,None]
        roi=image[y1:y2,x1:x2]
        roi[:]=(roi*(1-alpha)+np.array(color)*alpha).astype(np.uint8)
