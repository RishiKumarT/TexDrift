import React, { useEffect, useState } from 'react'

const api = '/api/v1/drift'
const replay = '/api/v1/replay'
const names = { ADWIN: 'ADWIN', PageHinkley: 'Page-Hinkley' }
const format = (n, digits = 3) => n == null ? '—' : Number(n).toFixed(digits)

const range = values => values?.map(value => format(value)).join(' / ') ?? 'Unavailable'

function CaseResults({ experiment }) {
  return <section className="panel"><h2>Development experiment</h2>
    <p>Historical calibration chose {names[experiment.calibration.policy]} · {experiment.calibration.profile}. Scenario onsets are used for scoring here.</p>
    {experiment.operational_policy && <p>Approved short-stream policy: {names[experiment.operational_policy.policy] ?? 'Insufficient detection evidence'} {experiment.operational_policy.settings[experiment.operational_policy.policy]}.
      Label audit runs independently.</p>}
    {experiment.baseline_summary && <p>Initial matches: ADWIN {experiment.baseline_summary.ADWIN.detected}/{experiment.baseline_summary.ADWIN.expected},
      Page-Hinkley {experiment.baseline_summary.PageHinkley.detected}/{experiment.baseline_summary.PageHinkley.expected}.
      Historical operational matches: {experiment.summary.operational?.detected ?? "unavailable"}/{experiment.summary.operational?.expected ?? "unavailable"}.
      Label-confirmed performance episodes: {experiment.summary.labelled_performance.episodes}.</p>}
    <table><caption>Confirmed event comparison</caption>
      <thead><tr><th>Algorithm</th><th>Matched</th><th>Missed</th><th>Stable false episodes</th><th>False episodes / 1,000 frames</th><th>Delays, frames</th></tr></thead>
      <tbody>{Object.entries(names).map(([key, title]) => {
        const row = experiment.summary[key]
        return <tr key={key}><th>{title}</th><td>{row.detected}/{row.expected}</td>
          <td>{row.missed}</td><td>{row.false_episodes}</td><td>{format(row.false_episodes_per_1000, 1)}</td>
          <td>{row.delays_frames.join(', ') || '—'}</td></tr>
      })}</tbody>
    </table>
    <details><summary>Scenario outcomes</summary>
      <table><thead><tr><th>Scenario</th><th>Seed</th><th>Onset</th><th>ADWIN</th><th>Page-Hinkley</th></tr></thead>
        <tbody>{experiment.assessment.map(row => <tr key={row.scenario + row.seed}>
          <th>{row.scenario}</th><td>{row.seed}</td><td>{row.onset ?? 'Stable'}</td>
          {Object.keys(names).map(name => <td key={name}>{row.results[name].matched ? 'Detected · ' + row.results[name].delay_frames + ' frames' : (row.onset ? 'Missed' : 'Control')} · {row.results[name].stable_false_episodes} stable false</td>)}
        </tr>)}</tbody>
      </table>
    </details>
  </section>
}

function Episode({ event, session }) {
  const source = replay + '/sessions/' + session + '/frames/'
  const impact = event.impact
  return <details><summary>Frame {event.sequence} · {event.category} · {(names[event.algorithm] ?? 'Released-label audit')} · {event.state}</summary>
    <p>{event.algorithm === 'LabelAudit' ? 'Independent performance evidence' : event.operational ? 'Operational policy' : 'Comparison algorithm'} · model v{event.model_version}, generation {event.deployment_generation} · {event.persistence_checks} persistent checks</p>
    <p>Largest departure {format(event.severity_effect_floors, 2)} times its effect floor.</p>
    {event.evidence.map(signal => <p key={signal.signal}>
      {signal.signal} · {signal.direction > 0 ? 'increase' : 'decrease'} · reference {format(signal.reference_mean)} · recent {format(signal.recent_mean)} · effect {format(signal.effect)} · {signal.alarm_sequence ? 'River alarm at ' + signal.alarm_sequence : 'Released-label evidence'}
    </p>)}
    <p>Released audit support {impact.images} images / {impact.defects} defects · recall {format(impact.recall)} · {impact.supported_loss ? 'Measured below-reference recall' : 'No supported below-reference recall at this point'}</p>
    <div className="samples">{[['Earlier frame', event.before_sequence], ['Confirmation frame', event.after_sequence]].map(([label, frame]) =>
      <figure key={label}><img alt={label} loading="lazy" src={source + frame} /><figcaption>{label} {frame}</figcaption></figure>)}</div>
  </details>
}

export function DriftPanel({ request, sessionId }) {
  const [report, setReport] = useState(null)
  const [experiment, setExperiment] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    let timer
    setReport(null)
    setError('')
    request(api + '/comparison').then(value => { if (active) setExperiment(value) }).catch(() => {})
    if (!sessionId) return undefined
    async function poll() {
      try {
        const value = await request(api + '/sessions/' + sessionId + '/refresh', { method: 'POST' })
        if (active) { setReport(value); setError('') }
      } catch (failure) {
        if (active) setError(failure.message)
      } finally {
        if (active) timer = setTimeout(poll, 2500)
      }
    }
    poll()
    return () => { active = false; clearTimeout(timer) }
  }, [request, sessionId])
  const latest = report?.timeline.at(-1)
  const summaries = report?.timeline.filter(row => Object.keys(row.evidence).length).at(-1)
  return <>
    <section className="panel"><h2>Drift detection</h2>
      {error && <p role="alert">{error}</p>}
      {report && <>
        <p>{report.processed} observations · {report.policy ? [names[report.policy], report.settings?.[report.policy], 'operational'].filter(Boolean).join(' ') : 'Insufficient operational detection evidence'} · {report.profile} · {report.policy_id ?? (report.calibration_id ? 'Historical calibration' : 'No approved policy for this reference')}</p>
        <p>Reference <code>{report.reference_id}</code> · River {report.river_version} · ADWIN δ {report.detector_configuration.ADWIN ?? report.detector_configuration.adwin_delta} · Page-Hinkley threshold {report.detector_configuration.PageHinkley ?? report.detector_configuration.ph_threshold}</p>
      </>}
      {latest && <>
        {report.revision && <p>Label audit {latest.states['LabelAudit:performance']} · {latest.audit_pending_images} newly released images in the next block</p>}
        <ul>{Object.entries(latest.states).map(([key, value]) => <li key={key}>{key.replace(':', ' · ')} · {value}</li>)}</ul>
        <p>Available audit: {latest.impact.images} images, {latest.impact.defects} defects · TP {latest.impact.tp} · FP {latest.impact.fp} · FN {latest.impact.fn} · precision {format(latest.impact.precision)} · recall {format(latest.impact.recall)}</p>
      </>}
      {summaries && <table><caption>Reference and recent observed signal means</caption>
        <thead><tr><th>Signal</th><th>Reference mean</th><th>Reference P10 / P90</th><th>Recent mean</th><th>Recent P10 / P90</th><th>Effect floor</th></tr></thead>
        <tbody>{Object.entries(summaries.evidence).filter(([key]) => key.startsWith((report.policy ?? 'PageHinkley') + ':'))
          .flatMap(([, entries]) => entries).map(row => <tr key={row.signal}>
            <th>{row.signal}</th><td>{format(row.reference_mean)}</td><td>{range(row.reference_p10_p90)}</td><td>{format(row.recent_mean)}</td><td>{range(row.recent_p10_p90)}</td><td>{format(row.floor)}</td>
          </tr>)}</tbody>
      </table>}
    </section>
    {!!report?.timeline.length && <details className="panel"><summary>Recent detector inputs</summary>
      <table><thead><tr><th>Frame</th>{Object.keys(latest.signals).map(key => <th key={key}>{key}</th>)}</tr></thead>
        <tbody>{report.timeline.slice(-24).map(row => <tr key={row.sequence}>
          <th>{row.sequence}</th>{Object.entries(row.signals).map(([key, value]) => <td key={key}>{format(value)}</td>)}
        </tr>)}</tbody>
      </table>
    </details>}
    {report && <section className="panel"><h2>Confirmed episodes</h2>
      {!report.episodes.length && <p>No confirmed episodes.</p>}
      {report.episodes.map(event => <Episode key={event.id} event={event} session={sessionId} />)}
    </section>}
    {report && <section className="panel"><h2>Raw algorithm alarms</h2>
      {!report.alarms.length && <p>No raw alarms.</p>}
      {!!report.alarms.length && <table><thead><tr><th>Frame</th><th>Algorithm</th><th>Signal</th><th>Value</th><th>ADWIN width</th><th>Confirmation stage</th></tr></thead>
        <tbody>{report.alarms.slice(-24).map((a, index) => <tr key={index}>
          <td>{a.sequence}</td><td>{names[a.algorithm]}</td><td>{a.signal}</td><td>{format(a.value)}</td><td>{a.width ?? '—'}</td><td>{a.disposition ?? 'Initial protocol'}</td>
        </tr>)}</tbody>
      </table>}
    </section>}
    {experiment && <CaseResults experiment={experiment} />}
  </>
}

