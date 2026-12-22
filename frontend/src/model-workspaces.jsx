import React, { useEffect, useRef, useState } from 'react'

const api = '/api/v1'
const datasetId = '5cddfde7-a927-4212-9d09-2450c8b3e2c6'

function usePolling(request, path) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    let timer
    async function poll() {
      try {
        const value = await request(path)
        if (active) { setData(value); setError('') }
      } catch (failure) {
        if (active) setError(failure.message)
      } finally {
        if (active) timer = setTimeout(poll, 3000)
      }
    }
    poll()
    return () => { active = false; clearTimeout(timer) }
  }, [request, path])
  return [data, error]
}

function Scores({ validation }) {
  const metrics = ['precision', 'recall', 'map50', 'map50_95']
  const rows = [['Overall', validation.overall], ...Object.entries(validation.per_class)]
  return <>
    <table>
      <caption>Local CPU validation · {validation.images} images</caption>
      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>mAP@50</th><th>mAP@50:95</th></tr></thead>
      <tbody>{rows.map(([name, scores]) => <tr key={name}>
        <th>{name}</th>{metrics.map(metric => <td key={metric}>{scores[metric]?.toFixed(3) ?? 'Unavailable'}</td>)}
      </tr>)}</tbody>
    </table>
    <p>{validation.false_positive_boxes_on_negatives} false-positive boxes across {validation.negative_images} defect-free images at confidence {validation.configuration.negative_operating_confidence}.</p>
  </>
}

function LossCurves({ history }) {
  const ref = useRef(null)
  const series = [
    { key: 'train/box_loss', label: 'Training box loss', color: '#14544f' },
    { key: 'val/box_loss', label: 'Validation box loss', color: '#924700' },
  ]
  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const context = canvas.getContext('2d')
    const width = canvas.width
    const height = canvas.height
    context.clearRect(0, 0, width, height)
    const keys = ['train/box_loss', 'val/box_loss']
    const ceiling = Math.max(0.001, ...history.flatMap(row => keys.map(key => row[key] ?? 0)))
    const first = history[0].epoch
    const span = Math.max(1, history.at(-1).epoch - first)
    keys.forEach((key, index) => {
      context.strokeStyle = index ? '#924700' : '#14544f'
      context.lineWidth = 3
      context.beginPath()
      let started = false
      for (const row of history) {
        if (row[key] == null) continue
        const x = 12 + (row.epoch - first) / span * (width - 24)
        const y = height - 12 - row[key] / ceiling * (height - 24)
        if (started) context.lineTo(x, y)
        else { context.moveTo(x, y); context.lineTo(x + 1, y); started = true }
      }
      context.stroke()
    })
  }, [history])
  if (!history.length) return null
  return <figure className="loss-figure">
    <figcaption>Box loss by epoch, {history[0].epoch}–{history.at(-1).epoch}</figcaption>
    <canvas ref={ref} width={624} height={180} aria-label="Training and validation box loss curves" role="img" />
    <p>{series.map(item => <span key={item.key} style={{ color: item.color }}>{item.label} {history.at(-1)[item.key]?.toFixed(3) ?? '—'} </span>)}</p>
  </figure>
}

export function TrainingWorkspace({ request }) {
  const [runs, pollingError] = usePolling(request, api + '/training')
  const [selected, setSelected] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const current = runs?.find(run => run.id === selected) || runs?.at(-1)
  async function submit(event, importResult) {
    event.preventDefault()
    const values = new FormData(event.currentTarget)
    const body = importResult ? values : JSON.stringify({
      epochs: Number(values.get('epochs')), batch: Number(values.get('batch')),
      imgsz: Number(values.get('imgsz')), smoke: values.has('smoke'),
    })
    setBusy(true)
    setMessage('')
    try {
      const response = await request(api + '/training/' + (importResult ? 'import' : 'cpu'), {
        method: 'POST', body, ...(importResult ? {} : { headers: { 'Content-Type': 'application/json' } }),
      })
      setSelected(response.id)
    } catch (failure) {
      setMessage(failure.message)
    } finally {
      setBusy(false)
    }
  }
  return <><h1>Training</h1>
    <section className="panel"><h2>Local CPU run</h2>
      <form className="form-grid" onSubmit={event => submit(event, false)}>
        <label>Epochs<input name="epochs" type="number" min="1" max="60" defaultValue="1" required /></label>
        <label>Batch size<input name="batch" type="number" min="1" max="16" defaultValue="4" required /></label>
        <label>Image size<select name="imgsz"><option>320</option><option>640</option></select></label>
        <label className="checkbox"><input name="smoke" type="checkbox" defaultChecked /> Smoke run on reduced subset</label>
        <button disabled={busy}>Queue CPU training</button>
      </form>
    </section>
    <section className="panel"><h2>External GPU run</h2>
      <p><a href={api + '/training/bundle'}>Download approved training bundle</a></p>
      <form className="form-grid" onSubmit={event => submit(event, true)}>
        <label>Colab or Kaggle result ZIP<input type="file" name="file" accept=".zip" required /></label>
        <label className="checkbox"><input type="checkbox" name="trusted" value="true" required /> This ZIP came from my trusted training run</label>
        <button disabled={busy}>Import and validate</button>
      </form>
    </section>
    {(message || pollingError) && <p role="alert">{message || pollingError}</p>}
    {current && <section className="panel"><h2>Run details</h2>
      <label>Run <select value={current.id} onChange={event => setSelected(event.target.value)}>
        {runs.map(run => <option key={run.id} value={run.id}>{run.origin} · {run.status} · {run.id.slice(0, 8)}</option>)}
      </select></label>
      <p>{current.status} · {current.origin === 'external_gpu' ? 'Externally executed GPU training' : 'Local CPU training'}</p>
      {current.error && <p role="alert">{current.error}</p>}
      <LossCurves history={current.history} />
      {current.evidence?.training && <>
        <p>Training duration {current.evidence.training.duration_s.toFixed(1)} s · {current.evidence.training.runtime.device_name ?? current.evidence.training.runtime.device}</p>
        {current.evidence.validation && <Scores validation={current.evidence.validation} />}
        {current.evidence.initiation_mode === 'operator_research'
          ? <p>Operator-initiated research · Independent promotion validation · Excluded from policy comparisons</p>
          : <p><a href={api + '/models/' + current.id + '/confusion-matrix'}>Local validation confusion matrix</a></p>}
      </>}
    </section>}
  </>
}

export function RegistryWorkspace({ request }) {
  const [state, pollingError] = usePolling(request, api + '/models')
  const [changes, historyError] = usePolling(request, api + '/models/deployment/history')
  const [message, setMessage] = useState('')
  async function activate(id) {
    try {
      await request(api + '/models/' + id + '/activate', { method: 'POST' })
      setMessage('Baseline activated.')
    } catch (failure) {
      setMessage(failure.message)
    }
  }
  return <><h1>Model registry</h1>
    {(message || pollingError) && <p role="status">{message || pollingError}</p>}
    {state && <p>Live deployment generation {state.generation}</p>}
    {state && !state.models.length && <p>No validated models are registered.</p>}
    {state?.models.map(model => <section className="panel" key={model.id}>
      <h2>YOLO11n · version {model.evidence.mlflow.version}</h2>
      <p>{state.active_id === model.id ? 'Active baseline' : 'Validated'} · {model.evidence.initiation_mode === 'operator_research' ? 'Operator-initiated research' : model.origin}</p>
      <p>MLflow run <code>{model.evidence.mlflow.run_id}</code></p>
      <p>Checkpoint SHA-256 <code>{model.evidence.checkpoint_sha256}</code></p>
      <p>FabriD v5 · seed {model.evidence.training.config.seed} · {model.evidence.training.config.epochs} configured epochs · {model.evidence.training.config.imgsz}px</p>
      <Scores validation={model.evidence.validation} />
      {!state.active_id && <button onClick={() => activate(model.id)}>Activate baseline</button>}
    </section>)}
    <section className="panel">
      <h2>Deployment history</h2>
      {historyError && <p role="alert">{historyError}</p>}
      {changes?.length === 0 && <p>No promotion or rollback has been executed in the live application.</p>}
      {changes?.length > 0 && <ul>{changes.map(change => <li key={change.generation}>
        Generation {change.generation} · {change.action} · {change.reason} · {change.created_at}
      </li>)}</ul>}
    </section>
  </>
}

export function InspectionWorkspace({ request }) {
  const [samples, sampleError] = usePolling(request, api + '/datasets/' + datasetId + '/samples?limit=12')
  const [result, setResult] = useState(null)
  const [source, setSource] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => () => { if (source.startsWith('blob:')) URL.revokeObjectURL(source) }, [source])
  async function submit(event) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const sample = form.get('sample')
    const upload = form.get('file')
    setResult(null)
    setError('')
    setBusy(true)
    try {
      if (upload?.size) {
        const body = new FormData()
        body.set('file', upload)
        setSource(URL.createObjectURL(upload))
        setResult(await request(api + '/inspection/image', { method: 'POST', body }))
      } else if (sample) {
        setSource(api + '/datasets/' + datasetId + '/images/train/' + sample)
        setResult(await request(api + '/inspection/dataset/train/' + sample, { method: 'POST' }))
      } else {
        setError('Choose an image or training sample.')
      }
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }
  return <><h1>Image inspection</h1><section className="panel">
    <form className="form-grid" onSubmit={submit}>
      <label>Upload image<input name="file" type="file" accept="image/jpeg,image/png,image/webp" /></label>
      <label>Or choose a training sample<select name="sample"><option value="">Select sample</option>
        {samples?.items.map(sample => <option key={sample.id}>{sample.id}</option>)}
      </select></label>
      <button disabled={busy}>{busy ? 'Inspecting…' : 'Run CPU inference'}</button>
    </form>
    {(error || sampleError) && <p role="alert">{error || sampleError}</p>}
    {source && <figure className="inspection-preview">
      <div className="preview" style={{ aspectRatio: result ? result.width + '/' + result.height : '4/3' }}>
        <img alt="Inspection input" src={source} />
        {result?.predictions.map((box, index) => {
          const [x1, y1, x2, y2] = box.xyxy
          return <div className="box" key={index} style={{ left: x1 / result.width * 100 + '%',
            top: y1 / result.height * 100 + '%', width: (x2 - x1) / result.width * 100 + '%',
            height: (y2 - y1) / result.height * 100 + '%' }}>
            <span>{box.class_name} {(box.confidence * 100).toFixed(1)}%</span>
          </div>
        })}
      </div>
      {result && <figcaption>Model predictions · version {result.model_version} · {result.inference_ms.toFixed(1)} ms · {result.predictions.length ? result.predictions.length + ' detections' : 'No defects predicted'}</figcaption>}
    </figure>}
  </section></>
}
