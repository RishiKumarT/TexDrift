import React, { useEffect, useState } from 'react'

const root = '/api/v1/adaptation'
const titles = {
  RETAIN_MODEL: 'Retain model', COLLECT_LABELS: 'Collect labels',
  RECALIBRATE_CONFIDENCE: 'Recalibrate confidence', FINE_TUNE: 'Fine-tune', FULL_RETRAIN: 'Full retrain',
}
const percent = n => n == null ? 'Unavailable' : (100 * n).toFixed(1) + '%'
const units = { gpu_minutes: 'GPU min', cpu_minutes: 'CPU min', labels: 'labels' }
const costs = values => values ? Object.entries(units).map(([key, unit]) => values[key] + ' ' + unit).join(' / ') : 'Unknown'

export function AdaptationWorkspace({ request }) {
  const [sessions, setSessions] = useState([])
  const [policy, setPolicy] = useState(null)
  const [budget, setBudget] = useState(null)
  const [history, setHistory] = useState([])
  const [session, setSession] = useState('')
  const [decision, setDecision] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function load() {
    const [runs, config, capacity, decisions] = await Promise.all([
      request('/api/v1/replay/sessions'), request(root + '/policy'),
      request(root + '/budgets'), request(root + '/decisions'),
    ])
    setSessions(runs.filter(row => row.reference_id && row.position > 0))
    setPolicy(config)
    setBudget(capacity)
    setHistory(decisions)
  }
  useEffect(() => { load().catch(failure => setError(failure.message)) }, [request])

  async function act(action) {
    setError('')
    setBusy(true)
    try {
      const value = await action()
      setDecision(value)
      await load()
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  return <>
    <h1>Adaptation</h1>
    {error && <p role="alert">{error}</p>}
    <section className="panel">
      <h2>Evaluate replay evidence</h2>
      {policy && <p>{policy.id} v{policy.version} · {policy.configuration.venue}</p>}
      <label>Replay <select value={session} onChange={event => setSession(event.target.value)}>
        <option value="">Select a replay</option>
        {sessions.map(row => <option key={row.id} value={row.id}>{row.id.slice(0, 8)} · {row.status} · frame {row.position}</option>)}
      </select></label>
      <button disabled={busy || !session} onClick={() => act(async () => {
        await request('/api/v1/drift/sessions/' + session + '/refresh', { method: 'POST' })
        return request(root + '/sessions/' + session + '/evaluate', { method: 'POST' })
      })}>Evaluate current frontier</button>
      {budget && <dl>
        <dt>Remaining</dt><dd>{costs(budget.remaining)}</dd>
        <dt>Used</dt><dd>{costs(budget.used)}</dd>
        <dt>Reserved by approvals</dt><dd>{costs(budget.reserved)}</dd>
      </dl>}
    </section>
    {decision && <section className="panel">
      <h2>{titles[decision.selected_action]}</h2>
      <p>Frame {decision.frontier} · model v{decision.model.model_version}, generation {decision.model.deployment_generation} · {decision.stale ? 'Stale deployment' : decision.state}</p>
      <p>{decision.explanation}</p>
      <p>Approval {decision.approval ? 'recorded' : 'pending or unnecessary'} · execution {decision.execution.replaceAll('_', ' ')} · validation {decision.validation.replaceAll('_', ' ')} · deployment {decision.deployment}</p>
      <p>Released audit: {decision.evidence.audit.images} images across {decision.evidence.audit.groups} groups.
        Eligible adaptation labels: {decision.evidence.adaptation.images}.</p>
      {decision.evidence.episodes.map(episode => <p key={episode.id}>
        {episode.algorithm} · {episode.category} · confirmed at frame {episode.sequence} · {episode.signals.join(', ')}
      </p>)}
      {decision.evidence.performance && <p>
        Comparable recall {percent(decision.evidence.performance.comparable_recall)} · class-adjusted reference {percent(decision.evidence.performance.reference_expected_recall)} ·
        lower bound on recall loss {percent(decision.evidence.performance.loss_lower_bound)}. The audit measures below-reference performance.
      </p>}
      <p>At the decision frontier: {costs(decision.budget.remaining)} available.</p>
      <table><caption>Intervention eligibility and estimated resources</caption>
        <thead><tr><th>Action</th><th>Eligible</th><th>Estimate</th><th>Reason</th></tr></thead>
        <tbody>{Object.entries(decision.options).map(([key, option]) => <tr key={key}>
          <th>{titles[key]}</th><td>{option.eligible ? 'Yes' : 'No'}</td><td>{costs(option.estimate.resources)}</td>
          <td>{option.reasons.join(' ') || 'Meets current gates'}</td>
        </tr>)}</tbody>
      </table>
      {decision.state === 'recommended' && !decision.approval && !decision.stale &&
        ['FINE_TUNE', 'FULL_RETRAIN', 'RECALIBRATE_CONFIDENCE'].includes(decision.selected_action) &&
        <button disabled={busy} onClick={() => act(() => request(root + '/decisions/' + decision.id + '/approve', { method: 'POST' }))}>
          Approve recommendation and reserve estimated capacity
        </button>}
    </section>}
    <section className="panel"><h2>Decision history</h2>
      {!history.length && <p>No recorded decisions.</p>}
      <ul>{history.map(row => <li key={row.id}><button disabled={busy} onClick={() => act(() => request(root + '/decisions/' + row.id))}>
        {titles[row.selected_action]} · {row.session_id.slice(0, 8)} · frame {row.frontier} · {row.approval ? 'approved' : row.state}
      </button></li>)}</ul>
    </section>
  </>
}

