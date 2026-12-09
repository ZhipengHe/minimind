import { useEffect, useMemo, useState } from 'react';
import { ByteLevelBpe, decodeBytes, isCompleteText, type Piece, type TokenizerFile } from './lib/bpe';

const SAMPLES: [string, string][] = [
  ['English', 'The sun sets in the west'],
  ['Chinese', '白日依山尽'],
  ['A rare word', 'antidisestablishmentarianism'],
  ['Rare characters', '饕餮'],
  ['A chat turn', '<|im_start|>user\nWhere are you from?<|im_end|>\n'],
  ['Code', 'def forward(self, x):\n    return self.weight * x'],
];

/** The repository's own vocabulary and merges, run in the browser. */
export function Playground() {
  const [tok, setTok] = useState<ByteLevelBpe | null>(null);
  const [failed, setFailed] = useState(false);
  const [text, setText] = useState(SAMPLES[0][1]);
  useEffect(() => {
    import('@repo/model/tokenizer.json')
      .then(m => setTok(new ByteLevelBpe(m.default as unknown as TokenizerFile)))
      .catch(() => setFailed(true));
  }, []);
  const pieces: Piece[] = useMemo(() => (tok ? tok.encode(text) : []), [tok, text]);
  const bytes = new TextEncoder().encode(text).length;
  const chars = [...text].length;
  return (
    <section className="block" aria-label="Tokenizer playground">
      <div className="block__head">
        <span className="block__kind">Try it</span>
        <span className="block__meta">model/tokenizer.json, running in this page</span>
      </div>
      <div className="block__body">
        <div className="field">
          <label htmlFor="play-text">Text to tokenize</label>
          <textarea id="play-text" value={text} spellCheck={false} onChange={e => setText(e.target.value)} />
        </div>
        <div className="chips">
          {SAMPLES.map(([label, sample]) => (
            <button className="chip" type="button" key={label} onClick={() => setText(sample)}>{label}</button>
          ))}
        </div>
        {failed && <p className="empty">The tokenizer file did not load. Check that model/tokenizer.json exists and reload the page.</p>}
        {!tok && !failed && <p className="empty">Loading the vocabulary.</p>}
        {tok && (
          <>
            <div className="stats" role="status">
              <span>Characters <b>{chars}</b></span>
              <span>Bytes <b>{bytes}</b></span>
              <span>Tokens <b>{pieces.length}</b></span>
              <span>Bytes a token <b>{pieces.length ? (bytes / pieces.length).toFixed(2) : '0'}</b></span>
            </div>
            <div className="tokens">
              {pieces.map((p, i) => {
                const alone = p.special ? p.raw : decodeBytes(p.bytes);
                const broken = !p.special && !isCompleteText(p.bytes);
                return (
                  <span className={`tok${p.special ? ' tok--special' : ''}${broken ? ' tok--broken' : ''}`} key={i} title={`stored as ${p.raw}`}>
                    {broken
                      ? p.bytes.map(b => b.toString(16).toUpperCase().padStart(2, '0')).join(' ')
                      : alone.replace(/\n/g, '↵').replace(/ /g, '␣')}
                    <small>{p.id}</small>
                  </span>
                );
              })}
            </div>
            <p className="empty" style={{ fontSize: 14 }}>
              The number under each token is its id. A dashed outline marks a token that ends inside a multi-byte
              character, so its bytes are shown in hexadecimal instead. A solid outline marks a control token.
            </p>
          </>
        )}
      </div>
    </section>
  );
}
