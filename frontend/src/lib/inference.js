export const MODELS=[{id:'tfidf',name:'TF-IDF + Logistic Regression',short:'TF-IDF + LR',type:'Lexical baseline',desc:'Weighted unigrams and bigrams with a balanced linear classifier.'},{id:'minilm',name:'MiniLM + Logistic Regression',short:'MiniLM + LR',type:'Semantic baseline',desc:'384-dimensional sentence embeddings with a linear classifier.'},{id:'average',name:'Probability Averaging',short:'Probability averaging',type:'Ensemble',desc:'Equal-weight average of the lexical and semantic model probabilities.'},{id:'hybrid_text',name:'Hybrid XGBoost with Text Features',short:'XGBoost + text',type:'Hybrid ensemble',desc:'Stacked probabilities combined with six headline characteristics.'},{id:'hybrid',name:'Hybrid XGBoost without Text Features',short:'XGBoost',type:'Ablation',desc:'Stacked probabilities without handcrafted features.'}];
// All inference is performed by the Go API. No model weights in the browser.
export const apiURL=(process.env.NEXT_PUBLIC_API_URL||(process.env.NODE_ENV==='development'?'http://localhost:8080':'')).replace(/\/+$/,'');
async function request(path,options={},timeout=65000){
 if(!apiURL)throw new Error('Set NEXT_PUBLIC_API_URL in your frontend environment and rebuild.');
 const controller=new AbortController(), timer=setTimeout(()=>controller.abort(),timeout);
 try{const res=await fetch(apiURL+path,{...options,signal:controller.signal,cache:'no-store'});
 const data=await res.json().catch(()=>null);
 if(!res.ok)throw new Error(data?.error||'API returned HTTP '+res.status);
 if(!data)throw new Error('Invalid JSON response from API.');return data;
 }catch(e){if(e.name==='AbortError')throw new Error('The API request timed out. Check the backend.');if(e instanceof TypeError)throw new Error('Cannot reach the Go API. Check API URL, HTTPS and CORS.');throw e;}finally{clearTimeout(timer);}
}
export async function getHealth(){return request('/health',{},5000);}
export async function analyze(text,id){
 const d=await request('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,model:id})});
 if(d.model!==id||!['Real','Fake'].includes(d.label)||typeof d.real!=='number'||typeof d.fake!=='number'||!Number.isFinite(d.real)||!Number.isFinite(d.fake)||d.real<0||d.fake<0||d.real>1||d.fake>1||Math.abs(d.real+d.fake-1)>.002||!Array.isArray(d.contributions)||d.contributions.some(c=>typeof c.term!=='string'||!Number.isFinite(c.value)))throw new Error('Invalid prediction response from Go API.');
 return {...d,text,model:id,source:d.source||'Go API'};
}
