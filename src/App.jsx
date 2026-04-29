import { useMemo, useState } from 'react';

const tokens = ['The', 'cat', 'sat'];
const targetToken = 'sat';
const learningRate = 0.1;

const before = {
  embeddings: [[1, 0], [0, 1], [1, 1]],
  Wq: [[0.8, 0.1], [0.2, 0.7]],
  Wk: [[0.6, 0.2], [0.1, 0.9]],
  Wv: [[0.7, -0.1], [0.3, 0.8]],
  Wo: [[1.2, -0.4, 0.5], [0.1, 0.9, -0.3]],
  logits: [1.1, 0.35, -0.16],
  probs: [0.6, 0.25, 0.15],
  loss: 0.51,
};

const grads = {
  Wq: [[0.1, -0.05], [0.08, -0.02]],
  Wk: [[0.06, -0.03], [0.04, -0.01]],
  Wv: [[0.12, 0.02], [0.09, 0.03]],
  Wo: [[0.22, -0.11, -0.08], [0.05, -0.07, -0.04]],
};

const after = {
  Wq: [[0.79, 0.105], [0.192, 0.702]],
  Wk: [[0.594, 0.203], [0.096, 0.901]],
  Wv: [[0.688, -0.102], [0.291, 0.797]],
  Wo: [[1.178, -0.389, 0.508], [0.095, 0.907, -0.296]],
  probs: [0.68, 0.2, 0.12],
  loss: 0.39,
};

const qkv = {
  Q: [[0.8, 0.1], [0.2, 0.7], [1.0, 0.8]],
  K: [[0.6, 0.2], [0.1, 0.9], [0.7, 1.1]],
  V: [[0.7, -0.1], [0.3, 0.8], [1.0, 0.7]],
};

const scores = [[0.5, 0.17, 0.67], [0.26, 0.65, 0.91], [0.76, 0.82, 1.58]];
const softmaxWeights = [[0.34, 0.24, 0.42], [0.23, 0.34, 0.43], [0.22, 0.23, 0.55]];
const context = [[0.73, 0.45], [0.69, 0.54], [0.76, 0.53]];

const glossary = [
  ['token', 'A single chunk of text, often a word in this toy example.'],
  ['embedding', 'A small vector of numbers representing a token.'],
  ['attention', 'A mechanism that decides what other tokens matter most.'],
  ['query', 'The vector that asks what information a token needs.'],
  ['key', 'The vector that advertises what information a token offers.'],
  ['value', 'The vector containing information that can be passed along.'],
  ['softmax', 'A function turning scores into probabilities that sum to 1.'],
  ['loss', 'A single number telling how wrong the prediction was.'],
  ['gradient', 'The direction and strength for changing a weight.'],
  ['learning rate', 'How large each weight update step should be.'],
  ['backpropagation', 'The method for sending error signals backward to compute gradients.'],
];

const steps = [
  { title: '1) Tokenization', formula: '"The cat sat" → ["The", "cat", "sat"]' },
  { title: '2) Embeddings', formula: 'x_token → embedding vector (2D here)' },
  { title: '3) Query, Key, Value Projections', formula: 'Q=XWq, K=XWk, V=XWv' },
  { title: '4) Attention Scores', formula: 'score(i,j)=Qi · Kj' },
  { title: '5) Softmax Attention Weights', formula: 'α(i,j)=softmax(score(i,*))' },
  { title: '6) Weighted Sum of Values', formula: 'context_i = Σ α(i,j)·Vj' },
  { title: '7) Prediction', formula: 'logits = context_last · Wo ; probs = softmax(logits)' },
  { title: '8) Loss Calculation', formula: 'Loss = -log P(target="sat")' },
  { title: '9) Backpropagation Overview', formula: 'Error signal flows backward through layers' },
  { title: '10) Gradient Calculation', formula: 'Compute ∂Loss/∂W for Wq,Wk,Wv,Wo' },
  { title: '11) Weight Update', formula: 'W_new = W_old - η·gradient' },
  { title: '12) Second Forward Pass', formula: 'Run forward pass again with updated weights' },
];

const Matrix = ({ data, precision = 2 }) => (
  <table className="text-sm border-collapse w-full">
    <tbody>
      {data.map((r, i) => (
        <tr key={i}>{r.map((v, j) => <td key={j} className="border p-1 text-center">{Number(v).toFixed(precision)}</td>)}</tr>
      ))}
    </tbody>
  </table>
);

export default function App() {
  const [step, setStep] = useState(0);
  const [beginner, setBeginner] = useState(true);

  const explanation = useMemo(() => beginner ?
    'We use tiny numbers so you can inspect every operation. Follow the highlighted panel and watch how values evolve.'
    : 'This is a deterministic 1-head self-attention mini-pipeline with toy tensors for pedagogical traceability.', [beginner]);

  const active = (n) => step === n ? 'ring-2 ring-indigo-500 bg-indigo-50' : 'bg-white';

  return (
    <div className="min-h-screen p-6 text-slate-800">
      <div className="max-w-6xl mx-auto space-y-4">
        <header className="bg-white rounded-xl shadow p-4">
          <h1 className="text-2xl font-bold">Tiny Transformer Learning Lab</h1>
          <p className="text-sm mt-1">{steps[step].title}</p>
          <p className="mt-2 text-sm">{explanation}</p>
          <p className="mt-2 font-mono text-xs bg-slate-100 p-2 rounded">{steps[step].formula}</p>
          <div className="mt-3 flex gap-2">
            <button onClick={() => setStep((s) => Math.max(0, s - 1))} className="px-3 py-2 bg-slate-200 rounded">Previous Step</button>
            <button onClick={() => setStep((s) => Math.min(steps.length - 1, s + 1))} className="px-3 py-2 bg-indigo-600 text-white rounded">Next Step</button>
            <button onClick={() => setStep(0)} className="px-3 py-2 bg-rose-500 text-white rounded">Reset</button>
            <button onClick={() => setBeginner((b) => !b)} className="ml-auto px-3 py-2 bg-emerald-500 text-white rounded">
              {beginner ? 'Beginner explanation' : 'Technical explanation'}
            </button>
          </div>
        </header>

        <div className="grid md:grid-cols-2 gap-4">
          <section className={`rounded-xl shadow p-4 ${active(0)}`}><h2 className="font-semibold">Tokens</h2><div className="flex gap-2 mt-2">{tokens.map((t) => <span key={t} className="px-3 py-1 rounded bg-slate-200">{t}</span>)}</div></section>
          <section className={`rounded-xl shadow p-4 ${active(1)}`}><h2 className="font-semibold">Embeddings</h2><Matrix data={before.embeddings} /></section>
          <section className={`rounded-xl shadow p-4 ${active(2)}`}><h2 className="font-semibold">Q / K / V</h2><div className="grid grid-cols-3 gap-2"><Matrix data={qkv.Q}/><Matrix data={qkv.K}/><Matrix data={qkv.V}/></div></section>
          <section className={`rounded-xl shadow p-4 ${active(3)}`}><h2 className="font-semibold">Attention Scores</h2><Matrix data={scores} /></section>
          <section className={`rounded-xl shadow p-4 ${active(4)}`}><h2 className="font-semibold">Softmax Weights</h2><Matrix data={softmaxWeights} /><div className="mt-2 space-y-1">{softmaxWeights[2].map((w, i) => <div key={i} className="flex items-center gap-2"><span className="w-12 text-xs">to {tokens[i]}</span><div className="h-3 bg-indigo-500 rounded" style={{ width: `${w * 100}%` }} /></div>)}</div></section>
          <section className={`rounded-xl shadow p-4 ${active(5)}`}><h2 className="font-semibold">Context Vectors</h2><Matrix data={context} /></section>
          <section className={`rounded-xl shadow p-4 ${active(6)} ${active(7)} ${active(11)}`}><h2 className="font-semibold">Prediction & Loss</h2>
            <div className="space-y-1 mt-2">{['sat','ran','slept'].map((w, i)=>{const p= step===11?after.probs[i]:before.probs[i]; return <div key={w} className="flex items-center gap-2"><span className="w-16">{w}</span><div className="h-3 bg-emerald-500 rounded" style={{width:`${p*100}%`}}/><span>{Math.round(p*100)}%</span></div>;})}</div>
            <p className="mt-2 text-sm">Target: <b>{targetToken}</b> | Loss: <b>{step===11?after.loss:before.loss}</b></p>
          </section>
          <section className={`rounded-xl shadow p-4 ${active(9)}`}><h2 className="font-semibold">Gradients (selected)</h2><div className="grid grid-cols-2 gap-2 text-xs"><div><p>∂L/∂Wq</p><Matrix data={grads.Wq}/></div><div><p>∂L/∂Wk</p><Matrix data={grads.Wk}/></div><div><p>∂L/∂Wv</p><Matrix data={grads.Wv}/></div><div><p>∂L/∂Wo</p><Matrix data={grads.Wo}/></div></div></section>
          <section className={`rounded-xl shadow p-4 ${active(10)}`}><h2 className="font-semibold">Weight Update Animation</h2>
            <p className="text-xs mb-2">new = old - {learningRate} × gradient</p>
            <div className="grid grid-cols-2 gap-2"><div><p className="text-xs">Wq before</p><Matrix data={before.Wq}/></div><div><p className="text-xs">Wq after</p><Matrix data={step>=10?after.Wq:before.Wq}/></div></div>
          </section>
        </div>

        <section className="bg-white rounded-xl shadow p-4">
          <h2 className="font-semibold">Glossary</h2>
          <div className="grid md:grid-cols-2 gap-2 mt-2 text-sm">
            {glossary.map(([k,v]) => <div key={k}><b>{k}:</b> {v}</div>)}
          </div>
        </section>
      </div>
    </div>
  );
}
