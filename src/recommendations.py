from __future__ import annotations

from typing import Any

import pandas as pd


def generate_recommendations(df: pd.DataFrame, forecast: pd.DataFrame | None = None, anomalies: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    if df.empty:
        return []

    latest = df.iloc[-1].copy()
    predicted_avg = float(forecast['predicted_water_l'].mean()) if forecast is not None and not forecast.empty else float(latest['total_water_consumption_l'])
    predicted_peak = float(forecast['predicted_water_l'].max()) if forecast is not None and not forecast.empty else float(latest['total_water_consumption_l'])
    recommendations: list[dict[str, Any]] = []

    if latest['server_workload_pct'] < 55 and latest['cooling_load_pct'] > 70:
        recommendations.append({
            'rule': 'low_workload_high_cooling',
            'message': 'Reduce cooling intensity during low server load windows to cut unnecessary water use.',
            'reason': 'Server load is below 55% while cooling demand remains above 70%, indicating excess cooling energy and water circulation.',
            'severity': 'medium',
            'metrics': {
                'server_workload_pct': round(float(latest['server_workload_pct']), 2),
                'cooling_load_pct': round(float(latest['cooling_load_pct']), 2),
                'water_flow_l_min': round(float(latest['water_flow_l_min']), 2),
            },
        })

    if predicted_peak > float(latest['total_water_consumption_l']) * 1.15:
        recommendations.append({
            'rule': 'high_predicted_usage',
            'message': 'Inspect the cooling and water systems in the next 24 hours as forecasted water demand is elevated.',
            'reason': 'The model projects a peak water demand more than 15% above the current level, signaling likely stress or inefficiency in cooling loops.',
            'severity': 'high',
            'metrics': {
                'current_total_water_l': round(float(latest['total_water_consumption_l']), 2),
                'predicted_peak_l': round(float(predicted_peak), 2),
                'predicted_avg_l': round(float(predicted_avg), 2),
            },
        })

    if latest['total_water_consumption_l'] > float(latest['server_workload_pct']) * 30 and latest['server_workload_pct'] < 60:
        recommendations.append({
            'rule': 'high_water_low_workload',
            'message': 'Investigate water inefficiency or a leak because water use is high despite moderate workload.',
            'reason': 'Consumption is elevated relative to load, suggesting poor cooling efficiency, line losses, or pump overuse.',
            'severity': 'high',
            'metrics': {
                'current_total_water_l': round(float(latest['total_water_consumption_l']), 2),
                'server_workload_pct': round(float(latest['server_workload_pct']), 2),
                'tank_level_pct': round(float(latest['tank_level_pct']), 2),
            },
        })

    if latest['reused_water_l'] > 0.5 * latest['total_water_consumption_l']:
        recommendations.append({
            'rule': 'high_reuse',
            'message': 'Increase reuse and recovery automation to maintain sustainable water operations.',
            'reason': 'A high share of water is already recycled, which is a positive signal; opportunities remain to expand recovery and minimize fresh make-up water.',
            'severity': 'low',
            'metrics': {
                'reused_water_l': round(float(latest['reused_water_l']), 2),
                'total_water_consumption_l': round(float(latest['total_water_consumption_l']), 2),
                'reuse_ratio_pct': round(float(latest['reused_water_l'] / latest['total_water_consumption_l'] * 100), 2),
            },
        })

    if anomalies:
        for event in anomalies[:2]:
            recommendations.append({
                'rule': 'anomaly_review',
                'message': 'Review the flagged anomaly window for abnormal cooling-water behavior.',
                'reason': 'The anomaly detector identified a sustained deviation in operational conditions, likely tied to cooling or flow instability.',
                'severity': 'medium',
                'metrics': {
                    'timestamp': str(event.get('timestamp', latest['timestamp'])),
                    'deviation_pct': round(float(event.get('deviation_pct', 0.0)), 2),
                    'anomaly_score': round(float(event.get('anomaly_score', 0.0)), 2),
                },
            })

    return recommendations
