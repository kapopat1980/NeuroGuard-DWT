const fs=require('fs');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,ImageRun,AlignmentType,WidthType,BorderStyle,ShadingType,SectionType,Footer,PageNumber}=require('/opt/npm-tools/node_modules/docx');
const P=JSON.parse(fs.readFileSync('paper.json','utf8'));
const FONT='Times New Roman', S=20; // 9.5pt
// numbering pass
let tn=0,fn=0; const T={},F={};
for(const b of P.blocks){ if(b[0]==='table'){T[b[1]]=++tn;} if(b[0]==='fig'){F[b[1]]=++fn;} }
const sub=t=>t.replace(/\{T:(\w+)\}/g,(m,k)=>'Table '+T[k]).replace(/\{F:(\w+)\}/g,(m,k)=>String(F[k]));
const run=(t,o={})=>new TextRun({text:t,font:FONT,size:o.size||S,bold:o.bold,italics:o.italics});
const para=(t,o={})=>new Paragraph({alignment:o.align||AlignmentType.JUSTIFIED,spacing:{before:o.before||0,after:o.after===undefined?130:o.after,line:o.line||306},keepNext:o.keepNext,indent:o.indent,children:(Array.isArray(t)?t:[run(t,o)])});
const COLW=4860, FULLW=10080;
let h1n=0,h2n=0;
function toBlocks(b){
  const k=b[0];
  if(k==='h1'){ if(b[1].startsWith('Data and Code')||b[1].startsWith('Appendix')) return [para(b[1].toUpperCase(),{bold:true,align:AlignmentType.CENTER,before:140,after:70,keepNext:true,size:20})]; h1n++;h2n=0; return [para(`${h1n}. ${b[1].toUpperCase()}`,{bold:true,align:AlignmentType.CENTER,before:140,after:70,keepNext:true,size:20})]; }
  if(k==='h2'){ h2n++; return [para(`${h1n}.${h2n} ${b[1]}`,{bold:true,italics:true,align:AlignmentType.LEFT,before:80,after:50,keepNext:true,size:S})]; }
  if(k==='p') return [para(sub(b[1]),{indent:{firstLine:200}})];
  if(k==='eq') return [para(b[1],{italics:true,align:AlignmentType.CENTER,before:40,after:80})];
  if(k==='code'){ const out=[para([run(`Algorithm: ${b[1].replace(/^Algorithm 1: /,'')}`,{bold:true,size:17})],{align:AlignmentType.LEFT,after:30,keepNext:true})];
    for(const l of b[2]) out.push(new Paragraph({spacing:{after:0,line:220},shading:{type:ShadingType.CLEAR,fill:'F2F2F2',color:'auto'},children:[new TextRun({text:l,font:'Courier New',size:14})]})); out.push(para('',{after:60})); return out; }
  if(k==='fig'){ const wide=b[4]; const wIn=wide?Math.min(b[3],6.95):Math.min(b[3],3.3); const px=b[5],py=b[6]; const hIn=wIn*py/px; const n=F[b[1]];
    return [new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:60,after:20},keepNext:true,children:[new ImageRun({type:'png',data:fs.readFileSync('figs/'+b[7]),transformation:{width:Math.round(wIn*96),height:Math.round(hIn*96)},altText:{title:`Figure ${n}`,description:b[2],name:`fig${n}`}})]}),
      para([run(`Fig. ${n}. `,{bold:true,size:17}),run(sub(b[2]),{size:17})],{align:AlignmentType.JUSTIFIED,after:100})]; }
  if(k==='table'){ const n=T[b[1]],wide=b[6]; const hdr=b[3],rows=b[4],w=b[5]; const tot=wide?FULLW:COLW; const sc=w.reduce((a,c)=>a+c,0); const cw=w.map(x=>Math.floor(x*tot/sc)); const sum=cw.reduce((a,c)=>a+c,0);
    const bd={style:BorderStyle.SINGLE,size:4,color:'888888'}; const borders={top:bd,bottom:bd,left:bd,right:bd};
    const mk=(txt,i,head)=>new TableCell({width:{size:cw[i],type:WidthType.DXA},borders,shading:head?{type:ShadingType.CLEAR,fill:'D9D9D9',color:'auto'}:undefined,margins:{top:30,bottom:30,left:50,right:50},children:[new Paragraph({alignment:AlignmentType.LEFT,spacing:{after:0,line:230},children:[new TextRun({text:sub(String(txt)),font:FONT,size:16,bold:head})]})]});
    const tbl=new Table({width:{size:sum,type:WidthType.DXA},columnWidths:cw,rows:[new TableRow({tableHeader:true,children:hdr.map((h,i)=>mk(h,i,true))}),...rows.map(r=>new TableRow({cantSplit:true,children:r.map((c,i)=>mk(c,i,false))}))]});
    return [para([run(`TABLE ${n}. `,{bold:true,size:17}),run(sub(b[2]),{size:17})],{align:AlignmentType.LEFT,before:80,after:40,keepNext:true}),tbl,para('',{after:80})]; }
  return [];
}
const isWide=b=>(b[0]==='table'&&b[6])||(b[0]==='fig'&&b[4]);
const footer=()=>new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:FONT,size:16})]})]});
const page={size:{width:12240,height:15840},margin:{top:1080,bottom:1080,left:1080,right:1080}};
const sections=[];
// title section
const tc=[];
tc.push(para(P.title,{bold:true,size:34,align:AlignmentType.CENTER,after:160,line:320}));
tc.push(para('[Author Name]',{size:22,align:AlignmentType.CENTER,after:20}));
tc.push(para('[Affiliation]',{size:20,italics:true,align:AlignmentType.CENTER,after:20}));
tc.push(para('[Email]',{size:20,align:AlignmentType.CENTER,after:140}));
tc.push(para([run('Abstract—',{bold:true,italics:true,size:19}),run(P.abstract,{bold:true,size:19})],{after:80}));
tc.push(para([run('Index Terms—',{bold:true,italics:true,size:19}),run(P.keywords,{italics:true,size:19})],{after:100}));
sections.push({properties:{type:SectionType.CONTINUOUS,page,column:{count:1}},footers:{default:footer()},children:tc});
// body groups
let cur=null,curWide=null;
const flush=()=>{ if(cur&&cur.length) sections.push({properties:{type:SectionType.CONTINUOUS,page,column:curWide?{count:1}:{count:2,space:360,equalWidth:true}},footers:{default:footer()},children:cur}); cur=[]; };
cur=[];curWide=false;
for(const b of P.blocks){ const w=!!isWide(b); if(w!==curWide){ flush(); curWide=w; } for(const x of toBlocks(b)) cur.push(x); }
// refs
if(curWide){flush();curWide=false;}
cur.push(para('REFERENCES',{bold:true,align:AlignmentType.CENTER,before:140,after:70,size:20,keepNext:true}));
P.refs.forEach((r,i)=>cur.push(new Paragraph({alignment:AlignmentType.JUSTIFIED,spacing:{after:40,line:220},indent:{left:360,hanging:360},children:[new TextRun({text:`[${i+1}] ${r}`,font:FONT,size:16})]})));
cur.push(para('Note: for [2], [4], [6] and [7] the given-name initials were not captured in the retrieved records, so only surnames (or the recorded initials) are shown; the author list of [7] is limited to the three surnames recorded. Only references fully verified through web search are cited; others are in a separate [VERIFY] list.',{size:15,italics:true,before:60}));
flush();
const doc=new Document({creator:'',title:P.title,styles:{default:{document:{run:{font:FONT,size:S}}}},sections});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('NeuroGuard-DWT_paper.docx',b);console.log('ok',tn,fn)});
