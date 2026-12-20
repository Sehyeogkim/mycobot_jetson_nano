import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
const source = fileURLToPath(new URL('./sense-gc',import.meta.url));
const clients = new Set();
let child;
function start() {
  if (child) return;
  const p = child=spawn(source,[],{stdio:['ignore','pipe','inherit']});
  createInterface({input:p.stdout}).on('line',line=>{
    if(p===child)for(const res of clients) if (!res.writableNeedDrain) res.write('data: '+line+'\n\n');
  });
  p.on('error',err=>{console.error(err.message);if(p===child){child=null;for (const res of clients)res.end('data: null\n\n');}});
  p.on('exit',()=>{if(p===child){child=null;for(const res of clients)res.end('data: null\n\n');}});
}
const server=createServer((req,res)=>{
  if(req.headers.host!=='127.0.0.1:18977'||!/^http:\/\/(?:127\.0\.0\.1|localhost):8978$/.test(req.headers.origin||'')||req.url!=='/right'||req.method!=='GET'){res.writeHead(403);res.end();return;}
  res.writeHead(200,{'Access-Control-Allow-Origin':req.headers.origin, 'Content-Type':'text/event-stream','Cache-Control':'no-cache, no-transform','Connection':'keep-alive','X-Accel-Buffering':'no'});
  res.write(': ready\n\n');
  clients.add(res);
  start();
  res.once('close',()=>{
    clients.delete(res);
    if(!clients.size){child?.kill();child=null}
  });
});
for(const signal of ['SIGTERM','SIGINT']) process.on(signal,()=>{child?.kill();process.exit(0)});
server.listen(18977,'127.0.0.1',()=>console.log('Right Sense SSE http://127.0.0.1:18977/right'));
