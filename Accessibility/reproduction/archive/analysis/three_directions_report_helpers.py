from pathlib import Path
import json
import hashlib
import re
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                               Table, TableStyle, PageBreak, KeepTogether)
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/pdf'
TMP = ROOT/'tmp/pdfs'
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
FONTROOT = Path('/usr/share/fonts/truetype/dejavu')
for name, file in [('Body','DejaVuSerif.ttf'),('BodyBold','DejaVuSerif-Bold.ttf'),
                   ('Sans','DejaVuSans.ttf'),('SansBold','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTROOT/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='Body',boldItalic='BodyBold')
pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='SansBold',italic='Sans',boldItalic='SansBold')
NAVY=colors.HexColor('#20344d')
BLUE=colors.HexColor('#2d6ca2')
GRAY=colors.HexColor('#566477')
PALE=colors.HexColor('#eef3f7')
WIDTH, HEIGHT=A4
MARGIN=49
CW=WIDTH-2*MARGIN
styles={
 'title':ParagraphStyle('title',fontName='SansBold',fontSize=24,leading=29,textColor=NAVY,spaceAfter=13),
 'subtitle':ParagraphStyle('subtitle',fontName='Sans',fontSize=12,leading=17,textColor=GRAY,spaceAfter=13),
 'h1':ParagraphStyle('h1',fontName='SansBold',fontSize=16,leading=21,textColor=NAVY,spaceAfter=12),
 'h2':ParagraphStyle('h2',fontName='SansBold',fontSize=11,leading=15,textColor=BLUE,spaceBefore=11,spaceAfter=6),
 'body':ParagraphStyle('body',fontName='Body',fontSize=9.7,leading=14.2,textColor=NAVY,spaceAfter=8),
 'small':ParagraphStyle('small',fontName='Sans',fontSize=8.1,leading=11.5,textColor=GRAY,spaceAfter=7),
 'table':ParagraphStyle('table',fontName='Sans',fontSize=8.3,leading=11.7,textColor=NAVY),
 'tablehead':ParagraphStyle('tablehead',fontName='SansBold',fontSize=8.3,leading=11.7,textColor=colors.white),
 'callout':ParagraphStyle('callout',fontName='SansBold',fontSize=10.5,leading=16,textColor=NAVY,
                         backColor=PALE,borderPadding=10,spaceBefore=5,spaceAfter=14),
}
story=[]

def p(s,style='body'):
    story.append(Paragraph(s,styles[style]))

def h(s): p(s,'h1')
def h2(s): p(s,'h2')
def page(): story.append(PageBreak())

def eq(s, size=14):
    # Render equations at high resolution so PDF body remains simple and robust.
    s=re.sub(r'\\(mathcal|mathbb|mathbf)\s+([A-Za-z])',r'\\\1{\2}',s)
    s=re.sub(r'\\sqrt([0-9])',r'\\sqrt{\1}',s)
    s=re.sub(r'\\sqrt(\\[A-Za-z]+)',r'\\sqrt{\1}',s)
    s=re.sub(r'\\frac([0-9])',r'\\frac{\1}',s)
    s=re.sub(r'\\le(?![A-Za-z])',r'\\leq',s)
    s=re.sub(r'\\ge(?![A-Za-z])',r'\\geq',s)
    key=hashlib.sha1((s+str(size)).encode()).hexdigest()[:14]
    path=TMP/(key+'.png')
    if not path.exists():
        fig=plt.figure(figsize=(.1,.1))
        txt=fig.text(0,0,'$'+s+'$',fontsize=size,math_fontfamily='stix',color='#20344d')
        fig.canvas.draw()
        bbox=txt.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        fig.set_size_inches(max(.1,bbox.width+.08),max(.1,bbox.height+.09))
        txt.set_position((.04/fig.get_figwidth(),(.045-bbox.y0)/fig.get_figheight()))
        fig.savefig(path,dpi=300,transparent=True,bbox_inches='tight',pad_inches=.025)
        plt.close(fig)
    reader=ImageReader(str(path)); wpx,hpx=reader.getSize()
    w,hgt=wpx*72/300,hpx*72/300
    scale=min(1,CW/w)
    im=Image(str(path),width=w*scale,height=hgt*scale)
    im.hAlign='CENTER'
    story.extend([Spacer(1,3),im,Spacer(1,8)])

def table(rows,widths):
    data=[[Paragraph(str(c),styles['tablehead' if i==0 else 'table'])
           for c in row] for i,row in enumerate(rows)]
    t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([
      ('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
      ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),
      ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
      ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),
      ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#c3cdd7'))]))
    story.extend([t,Spacer(1,10)])

def plot(filename,caption):
    path=ROOT/'analysis'/filename
    w,hh=ImageReader(str(path)).getSize()
    story.append(Image(str(path),width=CW,height=CW*hh/w))
    p(caption,'small')

def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#c3cdd7'));c.setLineWidth(.5)
    c.line(MARGIN,HEIGHT-33,WIDTH-MARGIN,HEIGHT-33)
    c.setFont('Sans',7.7);c.setFillColor(GRAY)
    c.drawString(MARGIN,HEIGHT-25,'GUARANTEES OF ML  /  WORKING RESEARCH NOTE')
    c.drawString(MARGIN,27,'21 November 2026  |  Derived results, numerical checks, and prior-work boundaries')
    c.drawRightString(WIDTH-MARGIN,27,str(doc.page))

