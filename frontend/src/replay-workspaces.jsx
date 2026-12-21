import React, { useEffect, useRef, useState } from 'react'
import { DriftPanel } from './drift-panel.jsx'

const root = '/api/v1/replay'
const scenarioNames = {
  stable: 'Stable', brightness_abrupt: 'Abrupt brightness', brightness_gradual: 'Gradual brightness',
  contrast: 'Contrast change', class_mix: 'Defect class proportions', fabric_appearance: 'Fabric appearance',
}
const classNames = ['Needle mark', 'Hole', 'Missing yarn', 'Stain']

function useReplayPoll(request, path) {
  const [value, setValue] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    let timer
    setValue(null)
    setError('')
    if (!path) return undefined
    async function poll() {
      try {
        const response = await request(path)
        if (live) { setValue(response); setError('') }
      } catch (failure) {
        if (live) setError(failure.message)
      } finally {
        if (live) timer = setTimeout(poll, 2000)
      }
    }
    poll()
    return () => { live = false; clearTimeout(timer) }
  }, [path, request])
  return [value, error]
}

function SignalPlot({ events, field, label, limit }) {
  const canvas = useRef(null)
  useEffect(() => {
    if (!canvas.current) return
    const c = canvas.current
    const ctx = c.getContext('2d')
    ctx.clearRect(0, 0, c.width, c.height)
    const values = events.map(field)
    const max = limit || Math.max(1, ...values.filter(Number.isFinite))
    ctx.lineWidth = 2
    ctx.strokeStyle = '#14544f'
    ctx.beginPath()
    let pen = false
    values.forEach((value, index) => {
      if (!Number.isFinite(value)) { pen = false; return }
      const x = 8 + index * (c.width - 16) / Math.max(values.length - 1, 1)
      const y = c.height - 8 - value / max * (c.height - 16)
      if (pen) ctx.lineTo(x, y)
      else { ctx.moveTo(x, y); ctx.lineTo(x + 1, y); pen = true }
    })
    ctx.stroke()
  }, [events, field, limit])
  return <figure className="loss-figure"><figcaption>{label}</figcaption>
    <canvas ref={canvas} width={420} height={105} role="img" aria-label={label} />
  </figure>
}

function LatestFrame({ sessionId, event }) {
  return <figure className="inspection-preview">
    <div className="preview" style={{ aspectRatio: event.width + '/' + event.height }}>
      <img alt={'Simulated replay frame ' + event.sequence} src={root + '/sessions/' + sessionId + '/frames/' + event.sequence} />
      {event.predictions.map((box, index) => {
        const [x1, y1, x2, y2] = box.xyxy
        return <div className="box" key={index} style={{ left: x1 / event.width * 100 + '%',
          top: y1 / event.height * 100 + '%', width: (x2 - x1) / event.width * 100 + '%',
          height: (y2 - y1) / event.height * 100 + '%' }}>
          <span>{box.class_name} {(box.confidence * 100).toFixed(1)}%</span>
        </div>
      })}
    </div>
    <figcaption>Frame {event.sequence} · model v{event.model_version} · generation {event.deployment_generation} · {event.inference_ms.toFixed(1)} ms · {event.signals.count} predictions</figcaption>
  </figure>
}

export function ReplayWorkspace({ request }) {
  const [sessions, sessionsError] = useReplayPoll(request, root + '/sessions')
  const [refs, refsError] = useReplayPoll(request, root + '/references')
  const [selected, setSelected] = useState('')
  const [scenario, setScenario] = useState('stable')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const id = selected || sessions?.at(-1)?.id
  const [session, statusError] = useReplayPoll(request, id ? root + '/sessions/' + id : null)
  const [events, eventError] = useReplayPoll(request, id ? root + '/sessions/' + id + '/events?limit=217' : null)
  const latest = events?.at(-1)

  async function act(path, options) {
    setBusy(true)
    setError('')
    try {
      const response = await request(path, { method: 'POST', ...options })
      setSelected(response.id)
    } catch (failure) {
      setError(failure.message)
    } finally { setBusy(false) }
  }

  function create(event) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const query = form.get('reference') ? '?reference_id=' + encodeURIComponent(form.get('reference')) : ''
    const body = { scenario }
    for (const key of ['seed', 'fps', 'count', 'onset', 'duration', 'factor', 'label_delay', 'target_class', 'target_fraction']) {
      if (form.has(key)) body[key] = Number(form.get(key))
    }
    act(root + '/sessions' + query, { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  }

  const controls = {
    created: ['start', 'stop'], queued: ['pause', 'stop'], running: ['pause', 'stop'], paused: ['resume', 'stop'],
  }
  return <><h1>Inspection replay</h1><p>Simulated replay using the approved FabriD development cohort.</p>
    <section className="panel">
      <h2>Create replay session</h2>
      <form className="form-grid" onSubmit={create}>
        <label>Scenario<select value={scenario} onChange={event => setScenario(event.target.value)}>
          {Object.entries(scenarioNames).map(([key, value]) => <option key={key} value={key}>{value}</option>)}
        </select></label>
        <label>Frames<input name="count" type="number" min="4" max="217" defaultValue="24" required /></label>
        <label>Target FPS<input name="fps" type="number" min=".1" max="5" step=".1" defaultValue="1.5" required /></label>
        <label>Seed<input name="seed" type="number" defaultValue="42" required /></label>
        <label>Label delay in frames<input name="label_delay" type="number" min="0" max="217" defaultValue="3" required /></label>
        <label>Visual reference<select name="reference"><option value="">None</option>
          {refs?.map(ref => <option key={ref.id} value={ref.id}>{ref.id.slice(0, 8)} · {ref.provenance.count} frames</option>)}
        </select></label>
        {scenario !== 'stable' && <label>Shift onset frame<input name="onset" type="number" min="2" defaultValue="9" required /></label>}
        {scenario === 'brightness_gradual' && <label>Ramp frames<input name="duration" type="number" min="2" defaultValue="8" required /></label>}
        {['brightness_abrupt', 'brightness_gradual', 'contrast'].includes(scenario) &&
          <label>Final factor<input name="factor" type="number" min=".15" max="1.8" step=".01" defaultValue=".65" required /></label>}
        {scenario === 'class_mix' && <>
          <label>Target class<select name="target_class">{classNames.map((name, i) => <option key={name} value={i}>{name}</option>)}</select></label>
          <label>Target image fraction<input name="target_fraction" type="number" min=".5" max="1" step=".05" defaultValue=".75" required /></label>
        </>}
        <button disabled={busy}>Create session</button>
      </form>
      <button className="reference-action" disabled={busy} onClick={() => act(root + '/references')}>Create stable reference session</button>
    </section>
    {(error || sessionsError || refsError || statusError || eventError) &&
      <p role="alert">{error || sessionsError || refsError || statusError || eventError}</p>}
    {!!sessions?.length && <label>Replay session <select value={id} onChange={event => setSelected(event.target.value)}>
      {sessions.map(row => <option key={row.id} value={row.id}>
        {row.id.slice(0, 8)} · {row.config.reference_fit ? 'Reference fit' : scenarioNames[row.config.scenario]} · {row.status}
      </option>)}
    </select></label>}
    {session && <section className="panel"><h2>{session.status} · {session.position}/{session.total} frames</h2>
      <progress value={session.position} max={session.total} />
      <div className="actions">{controls[session.status]?.map(action => <button key={action} onClick={() => act(root + '/sessions/' + id + '/' + action)} disabled={busy}>{action}</button>)}</div>
      {session.error && <p role="alert">{session.error}</p>}
      {latest && <LatestFrame sessionId={id} event={latest} />}
      <p>Session history: {session.history.map(entry => entry.status).join(' → ')}</p>
    </section>}
    {!!events?.length && <EventSignals events={events} />}
  </>
}

function EventSignals({ events }) {
  return <section className="panel"><h2>Monitoring signals</h2>
    <div className="samples">
      <SignalPlot events={events} field={row => row.visual.brightness} label="Brightness" limit={1} />
      <SignalPlot events={events} field={row => row.visual.centroid_distance} label="Distance to visual reference" limit={1} />
      <SignalPlot events={events} field={row => row.signals.count} label="Predicted defect count" />
      <SignalPlot events={events} field={row => row.signals.mean_confidence} label="Mean confidence of retained boxes" limit={1} />
    </div>
    <table><caption>Recent observations</caption><thead><tr><th>Frame</th><th>Logical time</th><th>Predictions</th><th>Confidence</th><th>Labels</th><th>TP / FP / FN</th></tr></thead>
      <tbody>{events.slice(-12).reverse().map(row => <tr key={row.sequence}>
        <th>{row.sequence}</th><td>{row.logical_seconds.toFixed(2)} s</td><td>{row.signals.count}</td>
        <td>{row.signals.mean_confidence?.toFixed(3) ?? '—'}</td>
        <td>{row.label_status === 'pending' ? 'Pending until frame ' + row.label_release_sequence : 'Available'}</td>
        <td>{row.performance ? [row.performance.tp, row.performance.fp, row.performance.fn].join(' / ') : '—'}</td>
      </tr>)}</tbody>
    </table>
  </section>
}

export function MonitoringWorkspace({ request }) {
  const [refs, refsError] = useReplayPoll(request, root + '/references')
  const [sessions, sessionsError] = useReplayPoll(request, root + '/sessions')
  const [selected, setSelected] = useState('')
  const id = selected || sessions?.at(-1)?.id
  const [events, observerError] = useReplayPoll(request, id ? root + '/sessions/' + id + '/events?limit=217' : null)
  return <><h1>Monitoring</h1>
    {(refsError || sessionsError || observerError) && <p role="alert">{refsError || sessionsError || observerError}</p>}
    {!refs?.length && <p>No fitted reference available.</p>}
    {refs?.map(ref => <section key={ref.id} className="panel">
      <h2>Reference {ref.id.slice(0, 8)}</h2>
      <p>{ref.provenance.count} stable development images · {ref.created_at}</p>
      <p>{ref.visual.encoder.architecture} · {ref.visual.encoder.dimensions} dimensions · {ref.visual.encoder.weights}</p>
      <p>Mean brightness {ref.visual.brightness.mean.toFixed(3)} · mean contrast {ref.visual.contrast.mean.toFixed(3)}</p>
      <p>Prediction reference model v{ref.prediction.model_version} · generation {ref.prediction.deployment_generation}</p>
      <p>Defect-positive frame rate {(100 * ref.prediction.defect_positive_rate).toFixed(1)}%</p>
    </section>)}
    {!!sessions?.length && <label>Inspect session <select value={id} onChange={event => setSelected(event.target.value)}>
      {sessions.map(session => <option key={session.id} value={session.id}>{session.id.slice(0, 8)} · {session.status}</option>)}
    </select></label>}
    {!!events?.length && <EventSignals events={events} />}
    <DriftPanel request={request} sessionId={id} />
  </>
}

