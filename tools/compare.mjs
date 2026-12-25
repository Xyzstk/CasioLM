import fs from "node:fs";
import vm from "node:vm";
import {createHash} from "node:crypto";

const [htmlFile, reportFile, outputFile] = process.argv.slice(2);
const page = fs.readFileSync(htmlFile);
if (createHash("sha256").update(page).digest("hex")!=="b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982")
    throw Error("Expected the pinned public Daughter step 400 page");
const html = page.toString("utf8");
const worker = html.split('id="worker">')[1].split("</script>")[0];
const meta = JSON.parse(html.match(/const meta = (.*);/)[1]);
const packed = Buffer.from(html.match(/const packed = '([^']+)'/)[1],"base64");
const context=vm.createContext({self:{}});
vm.runInContext(worker,context,{timeout:3000});
const responses=[];
context.self.postMessage=message=>{if(message.error)throw Error(message.error);responses.push(message)};
context.self.onmessage({data:{meta,bytes:packed.buffer.slice(packed.byteOffset,packed.byteOffset+packed.byteLength)}});
const comparisons=JSON.parse(fs.readFileSync(reportFile,"utf8")).runs.map(run=>{
    responses.length=0;
    context.self.onmessage({data:{input:"~"+run.prompt,temperature:run.temperature,length:24,count:1,seed:run.seed}});
    const ref=responses.filter(entry=>entry.text).at(-1).text;
    const expected=Array.from(ref,char=>Array.from(meta.page).indexOf(char));
    if(expected.length!==24 || expected.includes(-1)) throw Error("Unexpected token");
    const firstDiff=run.generated_ids.findIndex((token,index)=>token!==expected[index]);
    return {run:run.run,prompt:run.prompt,seed:run.seed,temperature:run.temperature,shared_prefix:firstDiff<0?24:firstDiff,
            reference:ref,calculator:run.output,repeated_trigrams:run.repeated_trigrams,distinct:run.distinct};
});
fs.writeFileSync(outputFile,JSON.stringify(comparisons,null,2));
for(const temp of new Set(comparisons.map(row=>row.temperature))){
    const batch=comparisons.filter(row=>row.temperature===temp);
    const mean=field=>batch.reduce((sum,row)=>sum+row[field],0)/batch.length;
    console.log(temp,batch.length,"prefix",mean("shared_prefix"),"repeats",mean("repeated_trigrams"),"distinct",mean("distinct"));
}
