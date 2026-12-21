import React, { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'
import { AdaptationWorkspace } from './adaptation-workspace.jsx'
import { ReplayWorkspace, MonitoringWorkspace } from './replay-workspaces.jsx'
import { TrainingWorkspace, RegistryWorkspace, InspectionWorkspace } from './model-workspaces.jsx'

const endpoint = '/api/v1/datasets'
const pageSize = 12

async function request(url, init) {
  const response = await fetch(url, init)
  const result = await response.json()
  if (!response.ok) {
    throw new Error(Array.isArray(result.detail)
      ? result.detail.map(item => item.msg).join(', ')
      : result.detail || 'Request failed')
  }
  return result
}

function ImportForm({ onImport }) {
  const [format, setFormat] = useState('coco')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function submit(event) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const lines = name => String(form.get(name) || '').split('\n').map(s => s.trim()).filter(Boolean)
    const spec = Object.fromEntries(form)
    spec.coco_files = lines('coco_files')
    spec.classes = lines('classes')
    spec.archive = spec.archive || null
    spec.groups_file = spec.groups_file || null
    spec.seed = Number(spec.seed)
    spec.unlabeled_are_negative = form.has('unlabeled_are_negative')
    setBusy(true)
    setError('')
    try {
      onImport(await request(endpoint + '/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(spec),
      }))
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }
  return <details className="panel">
    <summary>Register and audit a dataset</summary>
    <p>Place the extracted dataset in the local inbox. Paths are relative to that dataset directory, except the archive path.</p>
    <form onSubmit={submit} className="form-grid">
      <label>Name<input name="name" required /></label>
      <label>Version<input name="version" required /></label>
      <label>Official source URL<input name="source" type="url" required /></label>
      <label>License<input name="license" required /></label>
      <label>Inbox directory<input name="directory" required /></label>
      <label>Inbox archive<input name="archive" /></label>
      <label>Annotation format<select name="format" value={format} onChange={event => setFormat(event.target.value)}>
        <option value="coco">COCO JSON</option><option value="yolo-box">YOLO boxes</option><option value="yolo-polygon">YOLO polygons</option>
      </select></label>
      <label>Split seed<input name="seed" type="number" defaultValue="42" required /></label>
      {format === 'coco'
        ? <label>COCO JSON paths, one per line<textarea name="coco_files" required /></label>
        : <label>Class names in index order, one per line<textarea name="classes" required /></label>}
      <label>Group mapping JSON path<input name="groups_file" /></label>
      {format !== 'coco' && <label className="checkbox"><input type="checkbox" name="unlabeled_are_negative" /> Source confirms missing YOLO labels denote negatives</label>}
      <button disabled={busy}>{busy ? 'Registering…' : 'Register dataset'}</button>
      {error && <p role="alert">{error}</p>}
    </form>
  </details>
}

function SampleGrid({ dataset, classes }) {
  const [partition, setPartition] = useState('train')
  const [offset, setOffset] = useState(0)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let cancelled = false
    setResult(null)
    setError('')
    request(endpoint + '/' + dataset.id + '/samples?' + new URLSearchParams({ partition, offset, limit: pageSize }))
      .then(data => { if (!cancelled) setResult(data) })
      .catch(failure => { if (!cancelled) setError(failure.message) })
    return () => { cancelled = true }
  }, [dataset.id, partition, offset])
  return <section className="panel">
    <h2>Sample inspection</h2>
    <label>Partition <select value={partition} onChange={event => { setPartition(event.target.value); setOffset(0) }}>
      <option value="train">Training</option><option value="train_val">Training validation</option><option value="development">Development</option>
    </select></label>
    {error && <p role="alert">{error}</p>}
    {result && <>
      <p>{result.total ? offset + 1 : 0}–{offset + result.items.length} of {result.total} images</p>
      <div className="samples">{result.items.map(sample => <figure key={sample.id}>
        <div className="preview" style={{ aspectRatio: sample.width + '/' + sample.height }}>
          <img loading="lazy" alt="Textile dataset sample" src={[endpoint, dataset.id, 'images', partition, sample.id].join('/')} />
          {sample.boxes.map(([category, x1, y1, x2, y2], index) => <div key={index} className="box" style={{
            left: x1 / sample.width * 100 + '%', top: y1 / sample.height * 100 + '%',
            width: (x2 - x1) / sample.width * 100 + '%', height: (y2 - y1) / sample.height * 100 + '%',
          }} title={classes[category]?.name}><span>{classes[category]?.name}</span></div>)}
        </div>
        <figcaption>{sample.boxes.length ? sample.boxes.length + ' annotations' : 'Defect-free'}</figcaption>
      </figure>)}</div>
      <div className="actions">
        <button disabled={!offset} onClick={() => setOffset(offset - pageSize)}>Previous</button>
        <button disabled={offset + pageSize >= result.total} onClick={() => setOffset(offset + pageSize)}>Next</button>
      </div>
    </>}
  </section>
}

function DatasetDetails({ dataset }) {
  const report = dataset.report
  const source = report?.source
  const [error, setError] = useState('')
  async function retry() {
    try {
      setError('')
      await request(endpoint + '/' + dataset.id + '/dispatch', { method: 'POST' })
    } catch (failure) {
      setError(failure.message)
    }
  }
  return <>
    <section className="panel">
      <div className="heading"><h2>{dataset.name} · {dataset.version}</h2><span className="status">{dataset.status}</span></div>
      <p><a href={dataset.source}>Source record</a> · {dataset.license} · {dataset.format}</p>
      {dataset.status === 'queued' && <button onClick={retry}>Redispatch queued import</button>}
      {(error || dataset.error) && <p role="alert">{error || dataset.error}</p>}
      {source && <>
        <p>{source.images} audited images · {source.negatives} defect-free · {report.exact_duplicates} exact duplicates · {source.groups} related-image groups</p>
        <table><caption>Source class distribution</caption>
          <thead><tr><th>Defect</th><th>Boxes</th><th>Images</th><th>Groups</th></tr></thead>
          <tbody>{source.classes.map(item => <tr key={item.name}><th>{item.name}</th><td>{item.instances}</td><td>{item.positive_images}</td><td>{item.positive_groups}</td></tr>)}</tbody>
        </table>
      </>}
      {report?.partitions && <table><caption>Partition manifest · seed {report.split.seed}</caption>
        <thead><tr><th>Partition</th><th>Images</th><th>Groups</th><th>Defect-free</th></tr></thead>
        <tbody>{Object.entries(report.partitions).map(([name, row]) => <tr key={name}><th>{name}</th><td>{row.images}</td><td>{row.groups}</td><td>{row.negatives}</td></tr>)}</tbody>
      </table>}
      {Object.keys(report?.errors || {}).length > 0 && <details open><summary>Audit findings</summary>
        <p>{Object.entries(report.errors).map(([code, count]) => code + ' (' + count + ')').join(', ')}</p>
        {report.insufficient_support?.length > 0 && <p>{report.insufficient_support.join(', ')}</p>}
        <ul>{report.issue_examples.map((issue, index) => <li key={index}>{issue.file && issue.file + ' — '}{issue.detail}</li>)}</ul>
      </details>}
      {dataset.status === 'ready' && <p><a href={endpoint + '/' + dataset.id + '/export'}>Download YOLO configuration</a></p>}
    </section>
    {dataset.status === 'ready' && <SampleGrid dataset={dataset} classes={source.classes} />}
  </>
}

function DatasetWorkspace() {
  const [rows, setRows] = useState([])
  const [selected, setSelected] = useState('')
  const [error, setError] = useState('')
  const [loaded, setLoaded] = useState(false)
  useEffect(() => {
    let active = true
    let timer
    async function refresh() {
      try {
        const datasets = await request(endpoint)
        if (active) { setRows(datasets); setError(''); setLoaded(true) }
      } catch (failure) {
        if (active) setError(failure.message)
      } finally {
        if (active) timer = setTimeout(refresh, 3000)
      }
    }
    refresh()
    return () => { active = false; clearTimeout(timer) }
  }, [])
  const dataset = rows.find(row => row.id === selected) || rows[0]
  return <>
    <h1>Datasets</h1>
    <ImportForm onImport={row => { setRows(current => [...current.filter(item => item.id !== row.id), row]); setSelected(row.id) }} />
    {error && <p role="alert">{error}</p>}
    {!loaded && !error && <p>Loading datasets…</p>}
    {loaded && !rows.length && <p>No datasets have been registered.</p>}
    {!!rows.length && <label className="dataset-picker">Dataset <select value={dataset.id} onChange={event => setSelected(event.target.value)}>
      {rows.map(row => <option key={row.id} value={row.id}>{row.name} · {row.version}</option>)}
    </select></label>}
    {dataset && <DatasetDetails key={dataset.id} dataset={dataset} />}
  </>
}

const workspaces = {
  Datasets: DatasetWorkspace,
  Training: TrainingWorkspace,
  'Model registry': RegistryWorkspace,
  Inspection: InspectionWorkspace,
  Replay: ReplayWorkspace,
  Monitoring: MonitoringWorkspace,
  Adaptation: AdaptationWorkspace,
}

function App() {
  const [section, setSection] = useState('Datasets')
  const Workspace = workspaces[section]
  return <><header>TexDrift <span>Textile inspection research</span>
    <nav className="workspace-nav" aria-label="Workspaces">
      {Object.keys(workspaces).map(name => <button key={name} aria-pressed={section === name}
        onClick={() => setSection(name)}>{name}</button>)}
    </nav>
  </header><main><Workspace request={request} /></main></>
}

createRoot(document.getElementById('root')).render(<App />)
