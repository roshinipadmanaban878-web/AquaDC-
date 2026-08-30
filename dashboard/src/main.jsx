import React from 'react';
import ReactDOM from 'react-dom/client';
import './styles.css';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

function getSeverityColor(severity) {
  const map = {
    low: '#35d399',
    medium: '#fbbf24',
    high: '#f87171',
  };
  return map[severity] || '#8ab4f8';
}

function Dashboard() {
  const [current, setCurrent] = React.useState(null);
  const [history, setHistory] = React.useState([]);
  const [forecast, setForecast] = React.useState([]);
  const [anomalies, setAnomalies] = React.useState([]);
  const [recommendations, setRecommendations] = React.useState([]);

  React.useEffect(() => {
    async function loadData() {
      const [currentRes, historyRes, forecastRes, anomaliesRes, recRes] = await Promise.all([
        fetch(`${API_BASE}/api/current`),
        fetch(`${API_BASE}/api/history?limit=120`),
        fetch(`${API_BASE}/api/forecast`),
        fetch(`${API_BASE}/api/anomalies`),
        fetch(`${API_BASE}/api/recommendations`),
      ]);

      const currentJson = await currentRes.json();
      const historyJson = await historyRes.json();
      const forecastJson = await forecastRes.json();
      const anomalyJson = await anomaliesRes.json();
      const recJson = await recRes.json();

      setCurrent(currentJson.data);
      setHistory(historyJson.data || []);
      setForecast(forecastJson.data || []);
      setAnomalies(anomalyJson.data || []);
      setRecommendations(recJson.data || []);
    }
    loadData();
  }, []);

  const usageTrend = history.slice(0, 48).reverse();
  const forecastMax = Math.max(...(forecast.map((point) => Number(point.predicted_water_l) || 0)), 0);

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">AI-powered data center water intelligence</p>
          <h1>AquaDC</h1>
        </div>
        <div className="status-pill">Live operations: <span>Nominal</span></div>
      </header>

      <section className="metrics-grid">
        <div className="metric-card accent-blue">
          <label>Current water use</label>
          <strong>{formatNumber(current?.total_water_consumption_l, 0)} L/h</strong>
          <small>Latest recorded interval</small>
        </div>
        <div className="metric-card accent-green">
          <label>Daily usage</label>
          <strong>{formatNumber(history.reduce((sum, item) => sum + Number(item.total_water_consumption_l || 0), 0) / 24, 0)} L/day</strong>
          <small>Rolling estimate</small>
        </div>
        <div className="metric-card accent-amber">
          <label>Tank level</label>
          <strong>{formatNumber(current?.tank_level_pct, 1)}%</strong>
          <small>Reserve capacity</small>
        </div>
        <div className="metric-card accent-teal">
          <label>Reused water</label>
          <strong>{formatNumber(current?.reused_water_l, 0)} L</strong>
          <small>Water reclamation</small>
        </div>
      </section>

      <section className="board-grid">
        <div className="panel wide-panel">
          <div className="panel-header">
            <h2>24-hour water forecast</h2>
          </div>
          <div className="forecast-graph">
            {forecast.map((point) => (
              <div key={point.timestamp} className="bar-col" title={`${point.timestamp}: ${point.predicted_water_l} L`}>
                <span style={{ height: `${(Number(point.predicted_water_l) / Math.max(forecastMax, 1)) * 100}%` }} />
              </div>
            ))}
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2>Cooling demand</h2>
          </div>
          <div className="stat-list">
            <div><span>Cooling load</span><b>{formatNumber(current?.cooling_load_pct, 1)}%</b></div>
            <div><span>Flow rate</span><b>{formatNumber(current?.water_flow_l_min, 1)} L/min</b></div>
            <div><span>Ambient temp</span><b>{formatNumber(current?.ambient_temperature_c, 1)}°C</b></div>
          </div>
        </div>
      </section>

      <section className="board-grid two-col">
        <div className="panel">
          <div className="panel-header">
            <h2>Actual vs predicted</h2>
          </div>
          <div className="mini-chart">
            {usageTrend.map((item, index) => {
              const actual = Number(item.total_water_consumption_l || 0);
              const line = Math.max(actual * 0.8, 12);
              return <span key={`${item.timestamp}-${index}`} style={{ height: `${line / 1200 * 100}%` }} className="mini-bar" title={`${item.timestamp}: ${actual} L`} />;
            })}
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2>Anomaly alerts</h2>
          </div>
          <div className="alert-list">
            {anomalies.length === 0 ? (
              <p className="empty-state">No anomalies detected in the current dataset.</p>
            ) : (
              anomalies.slice(0, 4).map((item, index) => (
                <div key={`${item.timestamp}-${index}`} className="alert-item">
                  <strong>{new Date(item.timestamp).toLocaleString()}</strong>
                  <span>{formatNumber(item.deviation_pct, 1)}% deviation</span>
                </div>
              ))
            )}
          </div>
        </div>
      </section>

      <section className="board-grid two-col">
        <div className="panel">
          <div className="panel-header">
            <h2>Cause analysis</h2>
          </div>
          <ul className="cause-list">
            <li><span>Workload</span><b>{formatNumber(current?.server_workload_pct, 1)}%</b></li>
            <li><span>Temperature</span><b>{formatNumber(current?.ambient_temperature_c, 1)}°C</b></li>
            <li><span>Cooling</span><b>{formatNumber(current?.cooling_load_pct, 1)}%</b></li>
            <li><span>Flow</span><b>{formatNumber(current?.water_flow_l_min, 1)} L/min</b></li>
            <li><span>Time signal</span><b>Peak window</b></li>
          </ul>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2>Recommendations</h2>
          </div>
          <div className="recommendation-list">
            {recommendations.length === 0 ? (
              <p className="empty-state">No actionable recommendations at this time.</p>
            ) : (
              recommendations.map((item, index) => (
                <div key={`${item.rule}-${index}`} className="recommendation-item">
                  <div className="severity-dot" style={{ background: getSeverityColor(item.severity) }} />
                  <div>
                    <strong>{item.message}</strong>
                    <small>{item.reason}</small>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </section>

      <section className="panel history-panel">
        <div className="panel-header">
          <h2>Historical trends</h2>
        </div>
        <div className="history-table-wrap">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Water</th>
                <th>Workload</th>
                <th>Temp</th>
                <th>Cooling</th>
                <th>Reuse</th>
              </tr>
            </thead>
            <tbody>
              {history.slice(0, 10).map((item) => (
                <tr key={item.timestamp}>
                  <td>{new Date(item.timestamp).toLocaleString()}</td>
                  <td>{formatNumber(item.total_water_consumption_l, 0)} L</td>
                  <td>{formatNumber(item.server_workload_pct, 1)}%</td>
                  <td>{formatNumber(item.ambient_temperature_c, 1)}°C</td>
                  <td>{formatNumber(item.cooling_load_pct, 1)}%</td>
                  <td>{formatNumber(item.reused_water_l, 0)} L</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Dashboard />
  </React.StrictMode>,
);
