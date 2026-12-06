import type { ViewId } from '../types/workspace';

interface HeaderProps {
  activeView: ViewId;
  onNavigate: (view: ViewId) => void;
}

const NAV_ITEMS: ReadonlyArray<{ id: Exclude<ViewId, 'engine'>; label: string }> = [
  { id: 'detector', label: 'Detector' },
  { id: 'method', label: 'How it works' },
  { id: 'benchmarks', label: 'Benchmarks' },
];

export function Header({ activeView, onNavigate }: HeaderProps) {
  return (
    <header className="top">
      <a
        className="brand"
        href="#"
        aria-label="LEXSIFT home"
        onClick={(event) => {
          event.preventDefault();
          onNavigate('detector');
        }}
      >
        <img src="assets/logo-mark.svg" alt="" />
        <strong>
          LEX<span>SIFT</span>
        </strong>
      </a>

      <nav aria-label="Main navigation">
        {NAV_ITEMS.map((item) => {
          const isActive = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={isActive ? 'nav active' : 'nav'}
              aria-current={isActive ? 'page' : undefined}
              onClick={() => {
                onNavigate(item.id);
              }}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      <button
        type="button"
        className="local"
        aria-current={activeView === 'engine' ? 'page' : undefined}
        onClick={() => {
          onNavigate('engine');
        }}
      >
        <span className="dot" /> Engine manager <span aria-hidden="true">↗</span>
      </button>
    </header>
  );
}
