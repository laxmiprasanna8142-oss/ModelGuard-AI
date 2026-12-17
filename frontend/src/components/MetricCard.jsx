import React from "react";

export default function MetricCard({
  label,
  value,
  footnote,
  icon: Icon,
  tone = "accent",
}) {
  return (
    <div className="card kpi-card">
      <div className="kpi-top">
        <span className="kpi-label">{label}</span>
        {Icon && (
          <span className={`kpi-icon ${tone}`}>
            <Icon size={16} />
          </span>
        )}
      </div>
      <div className="kpi-value">{value}</div>
      {footnote && <div className="kpi-foot">{footnote}</div>}
    </div>
  );
}
