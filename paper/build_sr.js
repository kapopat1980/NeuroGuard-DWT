const fs=require('fs');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,ImageRun,AlignmentType,WidthType,BorderStyle,ShadingType,Footer,PageNumber}=require('/opt/npm-tools/node_modules/docx');
const P=JSON.parse(fs.readFileSync('paper_sr.json','utf8'));
const FONT='Times New Roman',S=22,TW=9360;
let tn=0,fn=0;const T={},F={};for(const b of P.blocks){if(b[0]==='table')T[b[1]]=++tn;if(b[0]==='fig')F[b[1]]=++fn;}
const sub=t=>t.replace(/\{T:(\w+)\}/g,(m,k)=>'Table '+T[k]).replace(/\{F:(\w+)\}/g,(m,k)=>String(F[k]));
const run=(t,o={})=>new TextRun({text:t,font:FONT,size:o.size||S,bold:o.bold,italics:o.italics});
const para=(t,o={})=>new Paragraph({alignment:o.align||AlignmentType.LEFT,spacing:{before:o.before||0,after:o.after===undefined?120:o.after,line:o.line||300},keepNext:o.keepNext,indent:o.indent,children:Array.isArray(t)?t:[run(t,o)]});
const cparas=(t,o={})=>{const parts=[];let last=0;const re=/\[(\d{1,2}(?:,\d{1,2})*)\]/g;let mm;while((mm=re.exec(t))){if(mm.index>last)parts.push(new TextRun({text:t.slice(last,mm.index),font:FONT,size:S}));parts.push(new TextRun({text:mm[1],font:FONT,size:S,superScript:true}));last=mm.index+mm[0].length;}if(last<t.length)parts.push(new TextRun({text:t.slice(last),font:FONT,size:S}));return new Paragraph({alignment:AlignmentType.LEFT,spacing:{after:120,line:300},children:parts});};
let h1n=0,h2n=0;
function blk(b){const k=b[0];
 if(k==='h1')return[para(b[1],{bold:true,before:240,after:100,keepNext:true,size:26})];
 if(k==='h2')return[para(b[1],{bold:true,before:160,after:80,keepNext:true})];
 if(k==='p')return[cparas(sub(b[1]))];
 if(k==='eq')return[para(b[1],{italics:true,align:AlignmentType.CENTER,before:60,after:120})];
 if(k==='code'){const o=[para([run(b[1],{bold:true,size:20})],{after:40,keepNext:true})];for(const l of b[2])o.push(new Paragraph({spacing:{after:0,line:240},shading:{type:ShadingType.CLEAR,fill:'F2F2F2',color:'auto'},children:[new TextRun({text:l,font:'Courier New',size:16})]}));o.push(para('',{after:80}));return o;}
 if(k==='fig'){const wide=b[4];const w=wide?6.3:4.3;const h=w*b[6]/b[5];const n=F[b[1]];
  return[new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:120,after:40},keepNext:true,children:[new ImageRun({type:'png',data:fs.readFileSync('figs/'+b[7]),transformation:{width:Math.round(w*96),height:Math.round(h*96)},altText:{title:`Figure ${n}`,description:b[2],name:`fig${n}`}})]}),
  para([run(`Fig. ${n}  `,{bold:true,size:20}),run(sub(b[2]),{size:20})],{after:160,line:260})];}
 if(k==='table'){const n=T[b[1]],wide=b[6],hdr=b[3],rows=b[4],w=b[5];const tot=wide?TW:Math.min(TW,7200);const sc=w.reduce((a,c)=>a+c,0);const cw=w.map(x=>Math.floor(x*tot/sc));const sum=cw.reduce((a,c)=>a+c,0);
  const bd={style:BorderStyle.SINGLE,size:4,color:'999999'};const nb={style:BorderStyle.NONE,size:0,color:'FFFFFF'};
  const mk=(t,i,head,last)=>new TableCell({width:{size:cw[i],type:WidthType.DXA},borders:{top:head?bd:nb,bottom:(head||last)?bd:nb,left:nb,right:nb},margins:{top:40,bottom:40,left:60,right:60},children:[new Paragraph({spacing:{after:0,line:240},children:[new TextRun({text:sub(String(t)),font:FONT,size:wide&&hdr.length>7?16:18,bold:head})]})]});
  const tbl=new Table({width:{size:sum,type:WidthType.DXA},columnWidths:cw,rows:[new TableRow({tableHeader:true,children:hdr.map((h,i)=>mk(h,i,true,false))}),...rows.map((r,ri)=>new TableRow({cantSplit:true,children:r.map((c,i)=>mk(c,i,false,ri===rows.length-1))}))]});
  return[para([run(`Table ${n}  `,{bold:true,size:20}),run(sub(b[2]),{size:20})],{before:160,after:60,keepNext:true,line:260}),tbl,para('',{after:120})];}
 return[];}
const ch=[];
ch.push(para(P.title,{bold:true,size:32,after:200,line:340}));
ch.push(para([run('Lakhichand Patil',{size:24}),new TextRun({text:'1',font:FONT,size:24,superScript:true}),run(', ',{size:24}),run('Kalpesh Popat',{size:24}),new TextRun({text:'2,*',font:FONT,size:24,superScript:true})],{after:60}));
ch.push(para('1 Fergusson College, Pune, Maharashtra, India',{size:20,italics:true,after:20}));
ch.push(para('2 Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India',{size:20,italics:true,after:20}));
ch.push(para('* Corresponding author: kapopat@gmail.com',{size:20,after:240}));
ch.push(para('Abstract',{bold:true,size:24,after:60}));
ch.push(para(P.abstract,{after:120}));
for(const b of P.blocks)for(const x of blk(b))ch.push(x);
const dec=[['Data availability',P.data],['Code availability',P.code],['Author contributions','Lakhichand Patil: Conceptualization, Methodology, Software, Investigation, Data curation, Formal analysis, Visualization, Writing – original draft. Kalpesh Popat: Conceptualization, Methodology, Validation, Resources, Supervision, Project administration, Writing – review and editing.'],['Competing interests','The authors declare no competing interests.'],['Funding','The authors declare that no funding was received for this work.'],['Ethics','The study uses only publicly available audio datasets and involves no human participants or animals.'],['Use of AI tools','An AI assistant (Claude, Anthropic) was used to help write the code, run the experiments and draft the manuscript text. The authors reviewed and take full responsibility for the content.']];

for(const [a,b] of dec)ch.push(para([run(a+'. ',{bold:true}),run(b)]));
ch.push(para('References',{bold:true,size:24,before:240,after:100,keepNext:true}));
P.refs.forEach((r,i)=>ch.push(new Paragraph({spacing:{after:70,line:260},indent:{left:400,hanging:400},children:[new TextRun({text:`${i+1}. ${r}`,font:FONT,size:20})]})));
const doc=new Document({creator:'',title:P.title,styles:{default:{document:{run:{font:FONT,size:S}}}},sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:1440,bottom:1440,left:1440,right:1440}},lineNumbers:{countBy:1,restart:'continuous'}},footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:FONT,size:18})]})]})},children:ch}]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('NeuroGuard_SciRep_manuscript.docx',b);console.log('ok',tn,fn)});
