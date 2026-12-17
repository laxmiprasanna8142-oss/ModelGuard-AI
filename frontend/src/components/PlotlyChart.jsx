import React, { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import { useApp } from "../context/AppContext";

export default function PlotlyChart({ data, layout = {}, height = 310 }) {
  const containerRef = useRef(null);
  const { theme } = useApp();

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return undefined;

    const isDark = theme === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const gridColor = isDark ? "rgba(148, 163, 184, 0.1)" : "rgba(15, 23, 42, 0.08)";

    const mergedLayout = {
      autosize: true,
      height,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      margin: { t: 24, r: 20, b: 42, l: 48, ...layout.margin },
      font: {
        family: "Inter, system-ui, sans-serif",
        size: 12,
        color: textColor,
        ...layout.font,
      },
      xaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        ...layout.xaxis,
      },
      yaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        ...layout.yaxis,
      },
      legend: {
        orientation: "h",
        y: -0.2,
        ...layout.legend,
      },
      ...layout,
    };

    const config = {
      responsive: true,
      displayModeBar: true,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
      displaylogo: false,
    };

    Plotly.react(element, data, mergedLayout, config);

    const observer = new ResizeObserver(() => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    });
    observer.observe(element);

    return () => {
      observer.disconnect();
      Plotly.purge(element);
    };
  }, [data, layout, height, theme]);

  return <div ref={containerRef} style={{ width: "100%", minHeight: `${height}px` }} />;
}
