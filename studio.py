"""Offline Ultimate-OCR-6-Studio for a single image."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image,ImageTk
from documents import read
from ocr import handwriting,thumbnail
from ocr import Reader,guard_rewrite

def replace_word(result,index,chosen):
    word=result.words[index]
    result.text=result.text[:word.start]+chosen+result.text[word.end:]
    delta=len(chosen)-len(word.text)
    word.end+=delta
    word.text=chosen
    for later in result.words[index+1:]:
        later.start+=delta
        later.end+=delta

class Studio:
    def __init__(self,root,im,result,before,profile,out):
        self.root=root
        self.im=im
        self.result=result
        self.before=before
        self.original=[w.text for w in result.words]
        self.profile=profile
        self.out=out
        self.page=hashlib.sha256(im.tobytes()).hexdigest()
        self.index=0
        self.done=set()
        self.zoom=1
        self.focus=None
        self.remember=tk.BooleanVar(value=False)
        root.title('Ultimate OCR 6   /   Studio')
        root.geometry('1200x770')
        root.minsize(890,560)
        bar=ttk.Frame(root,padding=14)
        bar.pack(fill='x')
        self.status=ttk.Label(bar,font=('Helvetica',16,'bold'))
        self.status.pack(side='left')
        ttk.Button(bar,text='Save review',command=self.save).pack(side='right')
        if profile:
            ttk.Checkbutton(bar,text='Learn approved words on SDrive',variable=self.remember).pack(side='right')
        body=ttk.Panedwindow(root,orient=tk.HORIZONTAL)
        body.pack(fill='both',expand=True)
        self.canvas=tk.Canvas(body,bg='#26292f',highlightthickness=0)
        body.add(self.canvas,weight=3)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<Button-1>',self.pick)
        self.canvas.bind('<Double-Button-1>',self.letter)
        right=ttk.Frame(body,padding=12)
        body.add(right,weight=2)
        tabs=ttk.Notebook(right)
        tabs.pack(fill='both',expand=True)
        self.text=tk.Text(tabs,width=38,height=12,wrap='word',font=('Helvetica',17),
                          padx=14,pady=14,spacing3=6,background='#ffffff',foreground='#172732')
        tabs.add(self.text,text='Transcription')
        if before is not None:
            old=tk.Text(tabs,width=38,wrap='word',font=('Helvetica',17),padx=14,pady=14)
            old.insert('1.0',before)
            old.configure(state='disabled')
            tabs.add(old,text='Previous model')
        self.detail=ttk.Label(right,wraplength=430)
        self.detail.pack(anchor='w',pady=8)
        self.entry=ttk.Combobox(right,font=('Helvetica',16))
        self.entry.pack(fill='x')
        self.entry.bind('<Return>',lambda e:self.decide(True))
        controls=ttk.Frame(right)
        controls.pack(fill='x',pady=10)
        for label,action in [('Accept ↵',lambda:self.decide(True)),('Reject',lambda:self.decide(False)),
                             ('Next ⇥',self.advance),('−',lambda:self.magnify(.5)),('+',lambda:self.magnify(2)),
                             ('Page',lambda:self.magnify(0))]:
            ttk.Button(controls,text=label,command=action,width=len(label)+1).pack(side='left')
        root.bind('<Tab>',lambda e:self.advance())
        root.bind('<Escape>',lambda e:self.decide(False))
        root.bind('<Command-s>',lambda e:self.save())
        self.redraw()
        if result.words:
            self.select(0)
        else:
            self.status.config(text='No words detected')
            self.entry.configure(state='disabled')

    def redraw(self):
        self.text.configure(state='normal')
        self.text.delete('1.0','end')
        self.text.insert('1.0',self.result.text)
        for i,w in enumerate(self.result.words):
            tag=f'w{i}'
            self.text.tag_add(tag,f'1.0+{w.start}c',f'1.0+{w.end}c')
            color='#c9eddc' if i in self.done or w.score>=.90 else '#ffebbb' if w.score>=.7 else '#ffc8c2'
            self.text.tag_configure(tag,background=color,underline=i==self.index)
            self.text.tag_bind(tag,'<Button-1>',lambda e,n=i:self.select(n))
        self.text.configure(state='disabled')

    def select(self,i):
        self.focus=None
        self.index=i
        w=self.result.words[i]
        self.status.config(text=f'Line {w.line}     {len(self.done)} of {len(self.result.words)} reviewed')
        self.detail.config(text=f'{w.score:.0%} provisional    '+', '.join(w.flags))
        self.entry.configure(values=list(dict.fromkeys([w.text]+w.alternatives)))
        self.entry.set(w.text)
        self.entry.selection_range(0,'end')
        self.entry.focus_set()
        self.redraw()
        self.text.see(f'1.0+{w.start}c')
        self.draw()

    def draw(self):
        width,height=self.canvas.winfo_width(),self.canvas.winfo_height()
        if min(width,height)<2:
            return
        scale=min(width/self.im.width,height/self.im.height)*self.zoom
        box=self.result.words[self.index].box if self.result.words else (0,0,*self.im.size)
        l,t,r,b=box
        cx,cy=self.focus or ((l+r)/2,(t+b)/2)
        x=max(0,min(self.im.width-width/scale,cx-width/scale/2))
        y=max(0,min(self.im.height-height/scale,cy-height/scale/2))
        area=(x,y,min(self.im.width,x+width/scale),min(self.im.height,y+height/scale))
        size=(max(1,round((area[2]-x)*scale)),max(1,round((area[3]-y)*scale)))
        self.photo=ImageTk.PhotoImage(self.im.resize(size,Image.Resampling.LANCZOS,box=area))
        self.view=x,y,scale
        self.canvas.delete('all')
        self.canvas.create_image(0,0,anchor='nw',image=self.photo)
        self.canvas.create_rectangle((l-x)*scale,(t-y)*scale,(r-x)*scale,(b-y)*scale,outline='#0071df',width=3)

    def magnify(self,factor):
        self.zoom=max(1,min(32,self.zoom*factor))
        self.draw()

    def letter(self,e):
        x,y,s=self.view
        self.focus=(x+e.x/s,y+e.y/s)
        self.magnify(2)

    def pick(self,e):
        x,y,s=self.view
        for i,w in enumerate(self.result.words):
            l,t,r,b=w.box
            if l<=x+e.x/s<r and t<=y+e.y/s<b:
                self.select(i)
                break

    def advance(self):
        n=len(self.result.words)
        pending=[j%n for j in range(self.index+1,self.index+1+n) if j%n not in self.done]
        if pending:
            self.select(next((i for i in pending if self.result.words[i].score<.90),pending[0]))
        else:
            self.status.config(text='Review complete')
        return 'break'

    def decide(self,accept):
        if not self.result.words:
            return
        i=self.index
        w=self.result.words[i]
        value=self.entry.get().strip() if accept else self.original[i]
        if accept and self.remember.get():
            if 'unlocated' in w.flags or 'estimated position' in w.flags:
                messagebox.showwarning('Approximate location','This region will not enter the profile.')
            elif value:
                try:
                    self.profile.remember(self.page,w.box,self.im.crop(w.box),self.original[i],value)
                except (OSError,ValueError) as exc:
                    messagebox.showerror('Profile unavailable',str(exc))
                    return
        replace_word(self.result,i,value)
        self.done.add(i)
        self.redraw()
        self.advance()

    def save(self):
        try:
            if self.profile:
                self.profile.check()
            if self.out.exists():
                folder=filedialog.askdirectory(initialdir=self.out.parent,title='Choose where to save a new review')
                if not folder:
                    return
                parent=Path(folder).resolve()
                if self.profile and not parent.is_relative_to(self.profile.root):
                    raise OSError('Choose a directory inside the SDrive profile')
                index=2
                while (parent/f'{self.out.name}-{index}').exists():
                    index+=1
                self.out=parent/f'{self.out.name}-{index}'
            self.out.mkdir(parents=True,mode=0o700)
            (self.out/'text.txt').write_text(self.result.text+'\n')
            (self.out/'description.md').write_text('# Recognition review\n\n'+
                f'{len(self.done)} of {len(self.result.words)} reviewed.\n\n'+'\n\n'.join(self.result.review()))
        except OSError as exc:
            messagebox.showerror('Choose a new output directory',str(exc))
            return
        self.status.config(text=f'Saved to {self.out.name}')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path,nargs='?')
    p.add_argument('--profile')
    p.add_argument('--out',type=Path)
    p.add_argument('--rotate',type=float)
    p.add_argument('--vocabulary',type=Path)
    p.add_argument('--specialist',type=Path)
    p.add_argument('--previous',type=Path)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--quant',choices=['Q8_0','Q5_K_M'])
    p.add_argument('--autocorrect',action='store_true')
    p.add_argument('--mode',choices=['fast','balanced','accurate','maximum'],default='balanced')
    args=p.parse_args()
    profile=None
    if args.profile:
        from personal import Profile
        profile=Profile(args.profile)
        tempfile.tempdir=str(profile.root)
    root=tk.Tk()
    root.withdraw()
    path=args.image or filedialog.askopenfilename()
    if not path:
        raise SystemExit
    folder=profile.root if profile else Path.home()/'Downloads'
    out=args.out or folder/(Path(path).stem+'-review')
    if profile and not out.resolve().is_relative_to(profile.root):
        p.error('Choose an output under the private profile directory')
    im=next(read(path)).image
    if im is None:
        p.error('Choose an image')
    reader=Reader(folder=args.model_dir,quant=args.quant)
    result=handwriting(im,reader,args,profile)
    if args.autocorrect:
        proposed=Reader(True,reader.folder.with_name(reader.folder.name+'-Autocorrect'),args.quant)(thumbnail(im,1600))
        safe,flags=guard_rewrite(result.text,proposed)
        result.notes.extend(flag for flag in flags if flag.startswith("Rejected"))
        for w,token in zip(result.words,safe.split()):
            if w.text!=token:
                w.alternatives.insert(0,token)
    before=Reader(folder=args.previous)(thumbnail(im,1600)) if args.previous else None
    Studio(root,im,result,before,profile,out)
    root.deiconify()
    root.mainloop()
