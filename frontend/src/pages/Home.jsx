import { Link } from 'react-router-dom';
import Icon from '../components/Icon.jsx';

const CAPABILITIES = [
  { icon: 'layers', title: 'Multi-signal analysis', text: 'Spatial, temporal and handcrafted forensic evidence are combined, so no single detector decides alone.' },
  { icon: 'eye', title: 'Interpretable output', text: 'Each result includes per-branch scores, forensic cues and a short diagnostic summary alongside the verdict.' },
  { icon: 'scan', title: 'Explicit uncertainty', text: 'Predictions close to the decision boundary are reported as Uncertain rather than forced into Real or Fake.' },
  { icon: 'shield', title: 'No fabricated signals', text: 'When a cue such as pulse or landmark motion cannot be measured, it is flagged as unavailable, never guessed.' },
];

const STEPS = [
  { icon: 'upload', title: 'Upload your video', text: 'Choose an MP4, AVI, MOV or MKV clip of up to 200 MB.' },
  { icon: 'film', title: 'Sample and locate faces', text: 'The system samples frames and uses MTCNN to crop the most prominent face from each.' },
  { icon: 'cpu', title: 'Extract and fuse signals', text: 'Three branches produce a combined 576-dimensional representation of the clip.' },
  { icon: 'check', title: 'Review the result', text: 'An RBF-SVM returns Real, Fake or Uncertain with probabilities and supporting signals.' },
];

const BRANCHES = [
  { title: 'Semantic branch', text: 'EfficientNet-B0 inspects a single face crop for spatial artifacts left by synthesis or blending.', chips: ['EfficientNet-B0', '256-D'] },
  { title: 'Temporal branch', text: 'ResNet-18 features over a 16-frame face sequence feed a 1-layer unidirectional LSTM to catch inter-frame inconsistency.', chips: ['ResNet-18 + 1-Layer LSTM', '256-D'] },
  { title: 'Forensic branch', text: 'Signal-processing cues: SRM noise residuals (24-D), LBP texture (21-D), landmark motion (12-D), rPPG pulse (4-D) and 2 validity flags.', chips: ['SRM · LBP · rPPG', '63-D'] },
];

const FAQ = [
  { q: 'What kinds of media can I analyze?', a: 'Video files only (MP4, AVI, MOV and MKV, up to 200 MB). The current pipeline is built around face crops sampled from video, and image analysis is not supported.' },
  { q: 'How accurate is it?', a: 'Evaluated across a balanced four-dataset test partition of 1,062 clips (459 real, 603 fake), the full 576-D hybrid model records 88.42% accuracy, 88.37% balanced accuracy, 94.62% ROC-AUC, and 88.24% macro-F1. The Technology page shows the complete confusion matrix, per-dataset breakdown, and 10-configuration ablation study. Treat every result as an estimate to be reviewed, not as proof.' },
  { q: 'What does “Uncertain” mean?', a: 'When the fake probability falls within a small margin around 0.50 (±0.05 by default), the model reports Uncertain instead of committing to a label. Those clips deserve manual review.' },
  { q: 'What if no face is visible in the video?', a: 'The pipeline is designed for footage containing a face. If MTCNN finds none, it falls back to the full frame, so results on such clips are less meaningful.' },
  { q: 'Are my uploads stored?', a: 'The server writes the upload to a temporary file only while it is analyzed, and deletes it when the request finishes. The analysis result is returned to your browser.' },
  { q: 'Which datasets was it built with?', a: 'The four-dataset pipeline uses Celeb-DF v2, Google/Jigsaw Deep Fake Detection (DFD), FaceForensics++ (c23), and GenVidBench (7,080 valid clips across identity-disjoint splits). Performance on content unlike that training data may differ.' },
];

export default function Home() {
  return (
    <>
      {/* ---------------- Hero ---------------- */}
      <section className="hero">
        <div className="container hero-grid">
          <div className="hero-copy fade-in">
            <span className="badge badge-accent" style={{ alignSelf: 'flex-start' }}>
              <span className="dot" /> Media authenticity analysis
            </span>
            <h1 className="h-display">See Beyond What&rsquo;s Real.</h1>
            <p className="lead">
              Verify digital media with intelligent deepfake detection. Analyze video to identify manipulated or
              AI-generated content, with the evidence behind every result.
            </p>
            <div className="hero-actions">
              <Link to="/analyze" className="btn btn-primary btn-lg">Analyze Media <Icon name="arrow" /></Link>
              <Link to="/architecture" className="btn btn-secondary btn-lg">Explore Technology</Link>
            </div>
            <div className="hero-note">
              <span><Icon name="check" /> Video: MP4, AVI, MOV, MKV</span>
              <span><Icon name="check" /> Real / Fake / Uncertain</span>
              <span><Icon name="check" /> Per-signal breakdown</span>
            </div>
          </div>

          <div className="schematic fade-in" role="img" aria-label="Schematic of the analysis pipeline: sampled frames feed three branches, which are fused and classified as real, uncertain or fake.">
            <div className="sch-bar">
              <div className="lights" aria-hidden="true"><i /><i /><i /></div>
              <span>analysis pipeline</span>
              <span>576-D</span>
            </div>
            <div className="sch-body">
              <div>
                <div className="sch-label"><span>Input · video clip</span><span>16 frames</span></div>
                <div className="sch-frames" aria-hidden="true">{Array.from({ length: 16 }, (_, i) => <i key={i} />)}</div>
              </div>
              <div>
                <div className="sch-label"><span>Feature branches</span><span>575-D</span></div>
                <div>
                  <Branch name="Semantic" detail="EfficientNet-B0" dim="256-D" w={100} />
                  <Branch name="Temporal" detail="ResNet-18 + 1-Layer LSTM" dim="256-D" w={100} />
                  <Branch name="Forensic" detail="SRM · LBP · landmarks · rPPG" dim="63-D" w={25} />
                </div>
              </div>
              <div className="sch-fuse">
                <span>Fusion + Ledoit-Wolf Mahalanobis → RBF-SVM</span>
                <span className="mono">+1-D</span>
              </div>
              <div>
                <div className="sch-label"><span>Possible outcomes</span></div>
                <div className="sch-outcomes">
                  <div><i style={{ background: '#3ec28a' }} />Real</div>
                  <div><i style={{ background: '#e0a53c' }} />Uncertain</div>
                  <div><i style={{ background: '#ef6b5f' }} />Fake</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---------------- Capabilities ---------------- */}
      <section className="section-tight">
        <div className="container">
          <div className="cap-grid">
            {CAPABILITIES.map((c) => (
              <div className="cap" key={c.title}>
                <span className="icon-box"><Icon name={c.icon} /></span>
                <h3>{c.title}</h3>
                <p>{c.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ---------------- Why it matters ---------------- */}
      <section className="section section-alt" id="why">
        <div className="container split">
          <div className="section-head" style={{ marginBottom: 0 }}>
            <span className="eyebrow">Why verification matters</span>
            <h2 className="h-section">Synthetic video is easy to make and hard to judge by eye.</h2>
            <p className="lead">
              Generative tools can now alter faces and fabricate footage that looks convincing. Verifying media before
              it is trusted or shared is becoming a basic part of newsrooms, security reviews and research.
            </p>
            <Link to="/architecture#limitations" className="link-arrow">Read the limitations <Icon name="arrow" /></Link>
          </div>
          <ul className="rows">
            <li><span className="num">01</span><h3>Detect manipulated media</h3><p>Flag video where faces have been swapped, blended or synthesized.</p></li>
            <li><span className="num">02</span><h3>Identify AI-generated content</h3><p>Look for spatial and temporal artifacts that generation pipelines tend to leave behind.</p></li>
            <li><span className="num">03</span><h3>Support authenticity review</h3><p>Give reviewers a probability and the supporting signals, to inform a human decision rather than replace it.</p></li>
            <li><span className="num">04</span><h3>Show how the result was reached</h3><p>Branch scores and forensic cues are surfaced so the outcome can be inspected and questioned.</p></li>
          </ul>
        </div>
      </section>

      {/* ---------------- How it works ---------------- */}
      <section className="section" id="how-it-works">
        <div className="container">
          <div className="section-head">
            <span className="eyebrow">How it works</span>
            <h2 className="h-section">From upload to verdict in four steps.</h2>
            <p className="lead">The same pipeline that was evaluated in the project runs on every upload.</p>
          </div>
          <ol className="steps">
            {STEPS.map((s, i) => (
              <li className="step" key={s.title}>
                <span className="step-num">0{i + 1}</span>
                <span className="icon-box"><Icon name={s.icon} /></span>
                <h3>{s.title}</h3>
                <p>{s.text}</p>
              </li>
            ))}
          </ol>
          <div style={{ marginTop: 40 }}>
            <Link to="/architecture#pipeline" className="link-arrow">See the full pipeline <Icon name="arrow" /></Link>
          </div>
        </div>
      </section>

      {/* ---------------- Technology ---------------- */}
      <section className="section on-dark" id="technology">
        <div className="container">
          <div className="section-head">
            <span className="eyebrow">Technology</span>
            <h2 className="h-section">A hybrid of learned and handcrafted evidence.</h2>
            <p className="lead">
              Deep networks catch what is hard to define by hand, while forensic signal processing adds physical
              cues that neural networks are not trained on directly.
            </p>
          </div>
          <div className="tech-grid">
            {BRANCHES.map((b) => (
              <div className="tech-cell" key={b.title}>
                <h3>{b.title}</h3>
                <p>{b.text}</p>
                <div className="tech-meta">{b.chips.map((c) => <span className="chip" key={c}>{c}</span>)}</div>
              </div>
            ))}
          </div>
          <div className="fusion-bar">
            <div><b>Fusion</b><span>256 + 256 + 63 = 575-D</span></div>
            <div><b>Distribution matching</b><span>Ledoit-Wolf Mahalanobis, +1-D → 576-D</span></div>
            <div><b>Classification</b><span>Scaler + RBF-SVM with an uncertainty margin</span></div>
          </div>
          <div className="fusion-bar" style={{ marginTop: 14 }}>
            <div><b>88.42% Accuracy</b><span>88.37% balanced accuracy (n = 1,062)</span></div>
            <div><b>94.62% ROC-AUC</b><span>11.60% Equal Error Rate (EER)</span></div>
            <div><b>88.24% Macro-F1</b><span>90.68% fake prec. · 85.59% real prec.</span></div>
            <div><b>4 Datasets</b><span>Celeb-DF v2 · DFD · FF++ c23 · GenVidBench</span></div>
          </div>
          <div style={{ marginTop: 32, display: 'flex', gap: 24, flexWrap: 'wrap' }}>
            <Link to="/architecture" className="link-arrow">Explore the technology <Icon name="arrow" /></Link>
            <Link to="/architecture#evaluation" className="link-arrow">View full evaluation report <Icon name="arrow" /></Link>
          </div>
        </div>
      </section>

      {/* ---------------- FAQ ---------------- */}
      <section className="section" id="faq">
        <div className="container split">
          <div className="section-head" style={{ marginBottom: 0 }}>
            <span className="eyebrow">FAQ</span>
            <h2 className="h-section">Questions, answered plainly.</h2>
            <p className="lead">What the system does, what it does not, and how to read its output.</p>
          </div>
          <div className="faq">
            {FAQ.map((f) => (
              <details key={f.q}>
                <summary>{f.q}<Icon name="plus" /></summary>
                <p className="answer">{f.a}</p>
              </details>
            ))}
          </div>
        </div>
      </section>

      {/* ---------------- CTA ---------------- */}
      <section className="section-tight section-alt">
        <div className="container cta-band">
          <div className="copy">
            <h2 className="h-section">Check a video now.</h2>
            <p className="lead">Upload a clip and review the classification with its supporting signals.</p>
          </div>
          <Link to="/analyze" className="btn btn-dark btn-lg">Analyze Media <Icon name="arrow" /></Link>
        </div>
      </section>
    </>
  );
}

function Branch({ name, detail, dim, w }) {
  return (
    <div className="sch-branch">
      <b>{name}</b>
      <span className="dim">{dim}</span>
      <small>{detail}</small>
      <div className="bar"><span style={{ width: `${w}%` }} /></div>
    </div>
  );
}
