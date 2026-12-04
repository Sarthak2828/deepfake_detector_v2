import { useRef, useState } from 'react';
import Icon from './Icon.jsx';

export const ACCEPT = '.mp4,.avi,.mov,.mkv,.webm';

export default function Dropzone({ onFile, disabled, maxMb = 100 }) {
  const inputRef = useRef(null);
  const [over, setOver] = useState(false);

  const pick = (files) => files && files.length && onFile(files[0]);

  return (
    <>
      <button
        type="button"
        className={`dropzone${over ? ' over' : ''}`}
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
        aria-describedby="dz-help"
      >
        <span className="icon-box"><Icon name="upload" /></span>
        <strong>Drag and drop a video here</strong>
        <small id="dz-help">MP4, AVI, MOV, MKV or WEBM · up to {maxMb} MB · one file at a time</small>
        <span className="btn btn-secondary">Browse files</span>
      </button>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT}
        hidden
        onChange={(e) => { pick(e.target.files); e.target.value = ''; }}
      />
    </>
  );
}
