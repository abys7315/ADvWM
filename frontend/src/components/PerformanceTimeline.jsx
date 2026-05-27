import { useEffect, useRef, useState } from 'react';
import * as d3 from 'd3';

import { getPerformanceTimeline } from '../services/api';

export default function PerformanceTimeline({ attackActive, defenseActive }) {
  const svgRef = useRef(null);
  const containerRef = useRef(null);
  const tooltipRef = useRef(null);
  const [dimensions, setDimensions] = useState({ w: 640, h: 320 });
  const dataRef = useRef(null);

  // Responsive resize
  useEffect(() => {
    const ro = new ResizeObserver(entries => {
      const { width } = entries[0].contentRect;
      setDimensions({ w: width, h: Math.max(280, width * 0.45) });
    });
    if (containerRef.current) ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  const [data, setData] = useState({ clean: [], attacked: [], defended: [] });

  useEffect(() => {
    const fetchData = async () => {
      try {
        const res = await getPerformanceTimeline();
        if (res.timeline) {
          const mapped = {
            clean: res.timeline.map(t => ({ ep: t.episode, r: t.clean_reward })),
            attacked: res.timeline.map(t => ({ ep: t.episode, r: t.attacked_reward })),
            defended: res.timeline.map(t => ({ ep: t.episode, r: t.defended_reward ?? t.attacked_reward }))
          };
          setData(mapped);
          dataRef.current = mapped;
        }
      } catch (e) {
        console.error(e);
      }
    };
    fetchData();
    let interval;
    if (attackActive) {
      interval = setInterval(fetchData, 5000);
    }
    return () => clearInterval(interval);
  }, [attackActive, defenseActive]);

  useEffect(() => {
    const { w, h } = dimensions;
    if (!dataRef.current || dataRef.current.clean.length === 0) return;
    const currentData = dataRef.current;

    const margin = { top: 24, right: 28, bottom: 44, left: 56 };
    const innerW = w - margin.left - margin.right;
    const innerH = h - margin.top - margin.bottom;

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();
    svg.attr('width', w).attr('height', h).attr('viewBox', `0 0 ${w} ${h}`);

    const defs = svg.append('defs');

    // Gradient for clean area
    const gradClean = defs.append('linearGradient').attr('id', 'area-clean').attr('x1', '0').attr('x2', '0').attr('y1', '0').attr('y2', '1');
    gradClean.append('stop').attr('offset', '0%').attr('stop-color', '#45B7D1').attr('stop-opacity', 0.18);
    gradClean.append('stop').attr('offset', '100%').attr('stop-color', '#45B7D1').attr('stop-opacity', 0.01);

    const gradDefended = defs.append('linearGradient').attr('id', 'area-defended').attr('x1', '0').attr('x2', '0').attr('y1', '0').attr('y2', '1');
    gradDefended.append('stop').attr('offset', '0%').attr('stop-color', '#4ECDC4').attr('stop-opacity', 0.14);
    gradDefended.append('stop').attr('offset', '100%').attr('stop-color', '#4ECDC4').attr('stop-opacity', 0.01);

    svg.append('rect').attr('width', w).attr('height', h).attr('fill', '#0d0d1a').attr('rx', 12);

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

    // Scales
    const xScale = d3.scaleLinear().domain([0, 200]).range([0, innerW]);
    const yScale = d3.scaleLinear().domain([0, 1000]).range([innerH, 0]);

    // Grid
    const yGrid = d3.axisLeft(yScale).ticks(5).tickSize(-innerW).tickFormat('');
    g.append('g').attr('class', 'grid').call(yGrid)
      .selectAll('line').attr('stroke', 'rgba(255,255,255,0.05)').attr('stroke-dasharray', '3 4');
    g.select('.grid .domain').remove();

    // Axes
    const xAxis = d3.axisBottom(xScale).ticks(8).tickSize(0);
    const yAxis = d3.axisLeft(yScale).ticks(5).tickSize(0)
      .tickFormat(d => d === 0 ? '' : `${d}`);

    g.append('g').attr('transform', `translate(0,${innerH})`).call(xAxis)
      .selectAll('text').attr('fill', 'rgba(255,255,255,0.4)').attr('font-size', 11).attr('font-family', 'Inter');
    g.append('g').call(yAxis)
      .selectAll('text').attr('fill', 'rgba(255,255,255,0.4)').attr('font-size', 11).attr('font-family', 'Inter');

    g.selectAll('.domain').attr('stroke', 'rgba(255,255,255,0.08)');

    // Axis labels
    g.append('text').attr('x', innerW / 2).attr('y', innerH + 36)
      .attr('text-anchor', 'middle').attr('fill', 'rgba(255,255,255,0.35)').attr('font-size', 12).attr('font-family', 'Inter')
      .text('Episodes');

    g.append('text').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -44)
      .attr('text-anchor', 'middle').attr('fill', 'rgba(255,255,255,0.35)').attr('font-size', 12).attr('font-family', 'Inter')
      .text('Cumulative Reward');

    // Line generator
    const lineGen = d3.line()
      .x(d => xScale(d.ep))
      .y(d => yScale(Math.max(0, Math.min(1000, d.r))))
      .curve(d3.curveCatmullRom.alpha(0.5));

    const areaGen = d3.area()
      .x(d => xScale(d.ep))
      .y0(innerH)
      .y1(d => yScale(Math.max(0, Math.min(1000, d.r))))
      .curve(d3.curveCatmullRom.alpha(0.5));

    // Draw areas
    g.append('path').datum(currentData.clean)
      .attr('fill', 'url(#area-clean)').attr('d', areaGen);

    const anyDefense = Object.values(defenseActive).some(Boolean);
    if (anyDefense) {
      g.append('path').datum(currentData.defended)
        .attr('fill', 'url(#area-defended)').attr('d', areaGen);
    }

    // Helper to animate a line
    function drawLine(sel) {
      const totalLength = sel.node().getTotalLength();
      sel.attr('stroke-dasharray', `${totalLength} ${totalLength}`)
        .attr('stroke-dashoffset', totalLength)
        .transition().duration(1800).ease(d3.easeCubicInOut)
        .attr('stroke-dashoffset', 0);
    }

    // Clean baseline line
    const cleanPath = g.append('path').datum(currentData.clean)
      .attr('fill', 'none')
      .attr('stroke', '#45B7D1').attr('stroke-width', 2.5)
      .attr('d', lineGen);
    drawLine(cleanPath);

    // Under attack line
    const attackPath = g.append('path').datum(currentData.attacked)
      .attr('fill', 'none')
      .attr('stroke', '#FF6B6B').attr('stroke-width', 2)
      .attr('stroke-dasharray', '6 3')
      .attr('d', lineGen)
      .attr('filter', 'drop-shadow(0 0 5px rgba(255,107,107,0.6))');
    drawLine(attackPath);

    // Defended line
    if (anyDefense) {
      const defPath = g.append('path').datum(currentData.defended)
        .attr('fill', 'none')
        .attr('stroke', '#4ECDC4').attr('stroke-width', 2.5)
        .attr('d', lineGen)
        .attr('filter', 'drop-shadow(0 0 5px rgba(78,205,196,0.6))');
      drawLine(defPath);
    }

    // Attack start line at episode 50
    const atkX = xScale(50);
    g.append('line')
      .attr('x1', atkX).attr('y1', 0).attr('x2', atkX).attr('y2', innerH)
      .attr('stroke', '#FF6B6B').attr('stroke-width', 1.5)
      .attr('stroke-dasharray', '5 4').attr('opacity', 0.7);
    g.append('text')
      .attr('x', atkX + 5).attr('y', 14)
      .attr('fill', '#FF6B6B').attr('font-size', 10).attr('font-family', 'Inter').attr('font-weight', 600)
      .text('Attack Start');

    // Defense active line at episode 100
    if (anyDefense) {
      const defX = xScale(100);
      g.append('line')
        .attr('x1', defX).attr('y1', 0).attr('x2', defX).attr('y2', innerH)
        .attr('stroke', '#4ECDC4').attr('stroke-width', 1.5)
        .attr('stroke-dasharray', '5 4').attr('opacity', 0.7);
      g.append('text')
        .attr('x', defX + 5).attr('y', 14)
        .attr('fill', '#4ECDC4').attr('font-size', 10).attr('font-family', 'Inter').attr('font-weight', 600)
        .text('Defense Active');
    }

    // Tooltip overlay
    const tooltip = d3.select(tooltipRef.current);
    const bisect = d3.bisector(d => d.ep).left;

    const overlay = g.append('rect')
      .attr('width', innerW).attr('height', innerH)
      .attr('fill', 'transparent').style('cursor', 'crosshair');

    const crosshair = g.append('line')
      .attr('y1', 0).attr('y2', innerH)
      .attr('stroke', 'rgba(255,255,255,0.2)').attr('stroke-width', 1)
      .attr('stroke-dasharray', '4 3').attr('opacity', 0);

    overlay
      .on('mousemove', function (event) {
        const [mx] = d3.pointer(event);
        const ep = Math.round(xScale.invert(mx));
        const ep0 = Math.max(0, Math.min(200, ep));
        const i = bisect(currentData.clean, ep0);
        const ci = Math.min(i, currentData.clean.length - 1);

        crosshair.attr('x1', mx).attr('x2', mx).attr('opacity', 1);

        tooltip.style('display', 'block')
          .style('left', `${mx + margin.left + 12}px`)
          .style('top', `${margin.top + 10}px`)
          .html(`
            <div style="color:#9090b0;margin-bottom:4px;font-size:10px">Episode ${ep0}</div>
            <div style="color:#45B7D1">Clean: ${currentData.clean[ci]?.r.toFixed(0) || '—'}</div>
            <div style="color:#FF6B6B">Attacked: ${currentData.attacked[ci]?.r.toFixed(0) || '—'}</div>
            ${anyDefense ? `<div style="color:#4ECDC4">Defended: ${currentData.defended[ci]?.r.toFixed(0) || '—'}</div>` : ''}
          `);
      })
      .on('mouseleave', () => {
        crosshair.attr('opacity', 0);
        tooltip.style('display', 'none');
      });

  }, [dimensions, defenseActive, attackActive]);

  const anyDefense = Object.values(defenseActive).some(Boolean);

  return (
    <div style={{
      background: 'var(--glass-bg)',
      border: '1px solid var(--glass-border)',
      borderRadius: 'var(--radius-lg)',
      padding: '20px',
      boxShadow: 'var(--shadow-card)',
    }}>
      {/* Header */}
      <div className="flex items-center justify-between" style={{ marginBottom: 16 }}>
        <div>
          <h3 style={{ fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>
            Performance Timeline
          </h3>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Cumulative reward over 200 episodes · Hover to inspect
          </div>
        </div>
      </div>

      {/* Chart */}
      <div ref={containerRef} style={{ width: '100%', position: 'relative' }}>
        <svg ref={svgRef} style={{ width: '100%', display: 'block' }} />
        <div ref={tooltipRef} className="tooltip-popup" style={{ display: 'none', position: 'absolute' }} />
      </div>

      {/* Legend */}
      <div className="flex items-center gap-5 flex-wrap" style={{ marginTop: 14 }}>
        {[
          { color: '#45B7D1', dash: false,  label: 'Clean Baseline' },
          { color: '#FF6B6B', dash: true,   label: 'Under Attack' },
          ...(anyDefense ? [{ color: '#4ECDC4', dash: false, label: 'With Defense' }] : []),
        ].map(({ color, dash, label }) => (
          <div key={label} className="flex items-center gap-2">
            <svg width="24" height="10">
              <line x1="0" y1="5" x2="24" y2="5" stroke={color} strokeWidth="2.5"
                strokeDasharray={dash ? '5 3' : 'none'} />
            </svg>
            <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{label}</span>
          </div>
        ))}
        <div className="flex items-center gap-2" style={{ marginLeft: 'auto' }}>
          <svg width="16" height="10">
            <line x1="8" y1="0" x2="8" y2="10" stroke="#FF6B6B" strokeWidth="1.5" strokeDasharray="3 2" />
          </svg>
          <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Ep.50: Attack</span>
          {anyDefense && <>
            <svg width="16" height="10" style={{ marginLeft: 6 }}>
              <line x1="8" y1="0" x2="8" y2="10" stroke="#4ECDC4" strokeWidth="1.5" strokeDasharray="3 2" />
            </svg>
            <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Ep.100: Defense</span>
          </>}
        </div>
      </div>
    </div>
  );
}
