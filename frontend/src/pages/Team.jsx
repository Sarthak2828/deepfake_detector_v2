import { REPO_URL } from '../components/Footer.jsx';
import { GithubIcon } from '../components/Icon.jsx';

const TEAM = [
  {
    roll: '102303497',
    name: 'Sarthak Gaba',
    role: 'Dataset collection, preprocessing, and preparation of training/testing data (Celeb-DF v2, DFD)',
  },
  {
    roll: '102303945',
    name: 'Hardik Abrol',
    role: 'Web interface development and backend integration (upload, processing, result display)',
  },
  {
    roll: '102303907',
    name: 'Gaurang Mangla',
    role: 'Temporal motion analysis and handcrafted forensic feature extraction modules',
  },
  {
    roll: '102303973',
    name: 'Yash Sidana',
    role: 'Semantic feature extraction (CNN-based vision models) and pipeline integration',
  },
  {
    roll: '102303268',
    name: 'Kaushik Arora',
    role: 'Machine learning classification models, system evaluation, and analysis',
  },
];

export default function Team() {
  return (
    <>
      <section className="page-head">
        <div className="container">
          <div className="inner">
            <span className="eyebrow">Team</span>
            <h1>Hybrid Framework for Detection of AI-Generated Media</h1>
            <p className="lead">Capstone project — BE Fourth Year, CoE/CSE, CPG 2026-30.</p>
            <p className="muted">
              Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, Patiala.
            </p>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="section-head" style={{ marginBottom: 32 }}>
            <h2 className="h-section">Project members</h2>
          </div>
          <ul className="team-grid">
            {TEAM.map((m) => (
              <li className="member" key={m.roll}>
                <span className="avatar" aria-hidden="true">{m.name.split(' ').map((p) => p[0]).join('')}</span>
                <div>
                  <b>{m.name}</b>
                  <span>{m.roll}</span>
                  <p className="muted" style={{ fontSize: 13.5, lineHeight: 1.5, margin: '8px 0 0' }}>
                    {m.role}
                  </p>
                </div>
              </li>
            ))}
          </ul>

          <div className="split" style={{ marginTop: 64 }}>
            <div className="stack-sm">
              <span className="eyebrow">Mentorship</span>
              <h3 className="h-sub" style={{ fontSize: '1.25rem' }}>Dr. Manpreet Singh</h3>
              <p className="muted">Assistant Professor, Computer Science and Engineering Department</p>
            </div>
            <div className="stack-sm">
              <span className="eyebrow">Source code</span>
              <p className="muted">The full pipeline, training scripts, evaluation reports and this interface are open in the repository.</p>
              <a href={REPO_URL} target="_blank" rel="noopener noreferrer" className="btn btn-secondary" style={{ marginTop: 8 }}>
                <GithubIcon width="16" height="16" /> View on GitHub
              </a>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
