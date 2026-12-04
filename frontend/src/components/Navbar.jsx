import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import Icon, { Logo } from './Icon.jsx';

const LINKS = [
  { to: '/', label: 'Home', end: true },
  { to: '/architecture', label: 'Technology' },
  { to: '/#how-it-works', label: 'How It Works', hash: true },
  { to: '/analyze', label: 'Detect Media' },
  { to: '/team', label: 'Team' },
];

export default function Navbar() {
  const [open, setOpen] = useState(false);
  const location = useLocation();

  useEffect(() => setOpen(false), [location.pathname, location.hash]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => e.key === 'Escape' && setOpen(false);
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <header className="nav">
      <div className="container nav-inner">
        <Link to="/" className="brand" aria-label="Hybrid Deepfake Detector — home">
          <Logo />
          <span>Hybrid Deepfake Detector</span>
        </Link>

        <nav aria-label="Primary" id="primary-nav" className={`nav-links${open ? ' open' : ''}`}>
          {LINKS.map((l) =>
            l.hash ? (
              <Link key={l.to} to={l.to} className="nav-link">
                {l.label}
              </Link>
            ) : (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.end}
                className={({ isActive }) => `nav-link${isActive && !(l.end && location.hash) ? ' active' : ''}`}
              >
                {l.label}
              </NavLink>
            )
          )}
          <Link to="/analyze" className="btn btn-primary nav-cta-mobile">
            Analyze Media
          </Link>
        </nav>

        <div className="nav-actions">
          <Link to="/analyze" className="btn btn-primary nav-cta-desktop">
            Analyze Media
          </Link>
          <button
            type="button"
            className="nav-toggle"
            aria-label={open ? 'Close menu' : 'Open menu'}
            aria-expanded={open}
            aria-controls="primary-nav"
            onClick={() => setOpen((v) => !v)}
          >
            <Icon name={open ? 'x' : 'menu'} />
          </button>
        </div>
      </div>
    </header>
  );
}
