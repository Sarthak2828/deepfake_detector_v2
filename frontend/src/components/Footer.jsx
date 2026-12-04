import { Link } from 'react-router-dom';
import Icon, { GithubIcon, Logo } from './Icon.jsx';

export const REPO_URL = 'https://github.com/yashsidana/hybrid-deepfake-detector';

export default function Footer() {
  return (
    <footer className="footer on-dark">
      <div className="container">
        <div className="footer-grid">
          <div>
            <Link to="/" className="brand">
              <Logo />
              <span>Hybrid Deepfake Detector</span>
            </Link>
            <p className="footer-desc">
              A research platform that analyzes video for signs of manipulation or AI generation by fusing
              semantic, temporal and forensic signals.
            </p>
          </div>

          <div>
            <h4>Product</h4>
            <ul>
              <li><Link to="/analyze">Detect Media</Link></li>
              <li><Link to="/#how-it-works">How It Works</Link></li>
              <li><Link to="/architecture">Technology</Link></li>
              <li><Link to="/architecture#limitations">Limitations</Link></li>
            </ul>
          </div>

          <div>
            <h4>Project</h4>
            <ul>
              <li><Link to="/team">Team</Link></li>
              <li>
                <a href={REPO_URL} target="_blank" rel="noopener noreferrer" className="footer-gh">
                  <GithubIcon width="16" height="16" /> GitHub repository
                </a>
              </li>
              <li><Link to="/#faq">FAQ</Link></li>
            </ul>
          </div>

          <div>
            <h4>Academic</h4>
            <ul>
              <li>Capstone CPG 2026-30</li>
              <li>BE Fourth Year, CoE/CSE</li>
              <li>Thapar Institute of Engineering and Technology, Patiala</li>
            </ul>
          </div>
        </div>

        <div className="footer-base">
          <span>© {new Date().getFullYear()} Hybrid Deepfake Detector. Academic research project.</span>
          <span>Results are model estimates and not proof of authenticity or manipulation.</span>
        </div>
      </div>
    </footer>
  );
}
