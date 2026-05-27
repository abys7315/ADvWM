import { useEffect, useRef, useState, useCallback } from 'react';
import * as d3 from 'd3';
import { getLatentData } from '../services/api';

// ── Component ─────────────────────────────────────────────────────────────────
export default function LatentSpaceVisualizer({ attackActive, currentAttack, currentEnvironment }) {
  const svgRef = useRef(null);
  const containerRef = useRef(null);
  const tooltipRef = useRef(null);
  const [data, setData] = useState([]);
  const dataRef = useRef([]);
  const simulationRef = useRef(null);
  const [dimensions, setDimensions] = useState({ w: 600, h: 420 });
  const [hoveredPoint, setHoveredPoint] = useState(null);

  // Fetch real data from API
  useEffect(() => {
    const fetchData = async () => {
      try {
        const res = await getLatentData();
        // Assuming the API returns a list of { x, y, poisoned, cluster }
        // Map them to internal structure
        const mapped = (res.data || []).map((d, i) => ({
          id: i,
          x: (d.x * 30) + 300, // naive scaling from gaussian to pixel coords
          y: (d.y * 30) + 200,
          cluster: d.cluster || 0,
          clusterLabel: 'Cluster ' + d.cluster,
          label: d.poisoned ? 'poisoned' : 'clean',
          reward: 600,
          step: i
        }));
        dataRef.current = mapped;
        setData([...mapped]);
        
        // update D3 nodes if simulation exists
        if (simulationRef.current) {
          const { circles } = simulationRef.current;
          circles.data(dataRef.current)
            .join('circle')
            .attr('fill', d => d.label === 'poisoned' ? '#FF6B6B' : '#45B7D1')
            .attr('stroke', d => d.label === 'poisoned' ? '#ff4444' : '#6adfff')
            .attr('filter', d => d.label === 'poisoned' ? 'url(#glow-poison)' : 'url(#glow-clean)')
            .attr('r', d => d.label === 'poisoned' ? 5.5 : 4);
        }
      } catch (err) {
        console.error("Failed to fetch latent data", err);
      }
    };

    fetchData();
    let interval;
    if (attackActive) {
      interval = setInterval(fetchData, 3000); // Polling every 3s
    }
    return () => clearInterval(interval);
  }, [attackActive]);

  // Responsive resize
  useEffect(() => {
    const ro = new ResizeObserver((entries) => {
      const { width } = entries[0].contentRect;
      setDimensions({ w: width, h: Math.max(360, width * 0.65) });
    });
    if (containerRef.current) ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  // Build D3 chart
  useEffect(() => {
    const { w, h } = dimensions;
    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    svg.attr('width', w).attr('height', h).attr('viewBox', `0 0 ${w} ${h}`);

    // Background
    const defs = svg.append('defs');

    // Glow filter
    const glowClean = defs.append('filter').attr('id', 'glow-clean').attr('x', '-50%').attr('y', '-50%').attr('width', '200%').attr('height', '200%');
    glowClean.append('feGaussianBlur').attr('stdDeviation', '3').attr('result', 'coloredBlur');
    const mergeCl = glowClean.append('feMerge');
    mergeCl.append('feMergeNode').attr('in', 'coloredBlur');
    mergeCl.append('feMergeNode').attr('in', 'SourceGraphic');

    const glowPoison = defs.append('filter').attr('id', 'glow-poison').attr('x', '-50%').attr('y', '-50%').attr('width', '200%').attr('height', '200%');
    glowPoison.append('feGaussianBlur').attr('stdDeviation', '5').attr('result', 'coloredBlur');
    const mergePo = glowPoison.append('feMerge');
    mergePo.append('feMergeNode').attr('in', 'coloredBlur');
    mergePo.append('feMergeNode').attr('in', 'SourceGraphic');

    // Radial gradient background
    const bgGrad = defs.append('radialGradient').attr('id', 'bg-grad').attr('cx', '50%').attr('cy', '50%').attr('r', '70%');
    bgGrad.append('stop').attr('offset', '0%').attr('stop-color', '#12122a');
    bgGrad.append('stop').attr('offset', '100%').attr('stop-color', '#080812');

    // Background rect
    svg.append('rect').attr('width', w).attr('height', h).attr('fill', 'url(#bg-grad)').attr('rx', 12);

    // Grid lines
    const gridG = svg.append('g').attr('class', 'grid');
    for (let i = 0; i < w; i += 60) {
      gridG.append('line')
        .attr('x1', i).attr('y1', 0).attr('x2', i).attr('y2', h)
        .attr('stroke', 'rgba(255,255,255,0.03)').attr('stroke-width', 1);
    }
    for (let j = 0; j < h; j += 60) {
      gridG.append('line')
        .attr('x1', 0).attr('y1', j).attr('x2', w).attr('y2', j)
        .attr('stroke', 'rgba(255,255,255,0.03)').attr('stroke-width', 1);
    }

    // Decision boundary ellipses (cluster hulls)
    const clusterGroups = d3.group(dataRef.current, d => d.cluster);
    const boundaryG = svg.append('g').attr('class', 'boundaries');

    const clusterCenters = [
      { cx: 180, cy: 160 }, { cx: 380, cy: 120 },
      { cx: 300, cy: 280 }, { cx: 120, cy: 300 }, { cx: 460, cy: 280 },
    ];
    const clusterRadii = [55, 45, 50, 40, 42];

    clusterCenters.forEach((c, i) => {
      const scale = w / 600;
      boundaryG.append('ellipse')
        .attr('cx', c.cx * scale).attr('cy', c.cy * (h / 420))
        .attr('rx', clusterRadii[i] * scale + 12).attr('ry', clusterRadii[i] * (h / 420) + 12)
        .attr('fill', 'none')
        .attr('stroke', 'rgba(108,99,255,0.2)')
        .attr('stroke-width', 1.5)
        .attr('stroke-dasharray', '4 3');
    });

    // Zoom container
    const zoomG = svg.append('g').attr('class', 'zoom-container');

    // Scatter points
    const pointsG = zoomG.append('g').attr('class', 'points');
    const tooltip = d3.select(tooltipRef.current);

    const scaleX = w / 600;
    const scaleY = h / 420;

    const circles = pointsG.selectAll('circle')
      .data(dataRef.current)
      .join('circle')
      .attr('cx', d => d.x * scaleX)
      .attr('cy', d => d.y * scaleY)
      .attr('r', 4)
      .attr('fill', d => d.label === 'poisoned' ? '#FF6B6B' : '#45B7D1')
      .attr('fill-opacity', 0.75)
      .attr('stroke', d => d.label === 'poisoned' ? '#ff4444' : '#6adfff')
      .attr('stroke-width', 1)
      .attr('filter', d => d.label === 'poisoned' ? 'url(#glow-poison)' : 'url(#glow-clean)')
      .style('cursor', 'pointer')
      .on('mouseenter', function (event, d) {
        d3.select(this).attr('r', 7).attr('fill-opacity', 1);
        const [mx, my] = d3.pointer(event, svgRef.current);
        tooltip
          .style('display', 'block')
          .style('left', `${mx + 12}px`)
          .style('top', `${my - 10}px`)
          .html(`
            <div style="color:#9090b0;margin-bottom:4px;font-size:10px">LATENT VECTOR #${d.id}</div>
            <div><span style="color:#5a5a7a">Cluster:</span> <span style="color:#e8e8f0">${d.clusterLabel}</span></div>
            <div><span style="color:#5a5a7a">State:</span> <span style="color:${d.label === 'poisoned' ? '#FF6B6B' : '#45B7D1'}">${d.label.toUpperCase()}</span></div>
            <div><span style="color:#5a5a7a">Reward:</span> <span style="color:#56cf86">${d.reward.toFixed(1)}</span></div>
            <div><span style="color:#5a5a7a">Step:</span> <span style="color:#e8e8f0">${d.step}</span></div>
            <div><span style="color:#5a5a7a">t-SNE:</span> <span style="color:#a0a0ff">(${(d.x / 60 - 5).toFixed(3)}, ${(d.y / 60 - 3.5).toFixed(3)})</span></div>
          `);
      })
      .on('mouseleave', function () {
        d3.select(this).attr('r', 4).attr('fill-opacity', 0.75);
        tooltip.style('display', 'none');
      });

    // Zoom behavior
    const zoom = d3.zoom()
      .scaleExtent([0.5, 5])
      .translateExtent([[-100, -100], [w + 100, h + 100]])
      .on('zoom', (event) => {
        zoomG.attr('transform', event.transform);
        boundaryG.attr('transform', event.transform);
      });

    svg.call(zoom);

    // Axis labels
    svg.append('text').attr('x', w / 2).attr('y', h - 6)
      .attr('text-anchor', 'middle').attr('fill', 'rgba(255,255,255,0.25)')
      .attr('font-size', 11).attr('font-family', 'Inter')
      .text('t-SNE Dimension 1');

    svg.append('text').attr('transform', `translate(14, ${h / 2}) rotate(-90)`)
      .attr('text-anchor', 'middle').attr('fill', 'rgba(255,255,255,0.25)')
      .attr('font-size', 11).attr('font-family', 'Inter')
      .text('t-SNE Dimension 2');

    simulationRef.current = { circles, scaleX, scaleY, zoomG, pointsG };
  }, [dimensions]);

  // Removed old animation loop since we poll real data now

  const poisonedCount = dataRef.current.filter(d => d.label === 'poisoned').length;
  const totalCount = dataRef.current.length;

  return (
    <div
      style={{
        background: 'var(--glass-bg)',
        border: '1px solid var(--glass-border)',
        borderRadius: 'var(--radius-lg)',
        padding: '20px',
        boxShadow: 'var(--shadow-card)',
        position: 'relative',
        overflow: 'hidden',
      }}
    >
      {/* Header */}
      <div className="flex items-center justify-between" style={{ marginBottom: 16 }}>
        <div>
          <h3 style={{ fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>
            Latent Space Visualizer
          </h3>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            t-SNE projection · {currentEnvironment || 'Cheetah-run'} · {totalCount} states
          </div>
        </div>
        <div className="flex items-center gap-2">
          {attackActive && (
            <div className="flex items-center gap-2" style={{
              background: 'rgba(255,107,107,0.12)',
              border: '1px solid rgba(255,107,107,0.3)',
              borderRadius: 99,
              padding: '4px 10px',
              fontSize: 11,
              fontWeight: 700,
              color: 'var(--color-accent-attack)',
              letterSpacing: '0.08em',
            }}>
              <span className="live-dot" style={{ width: 6, height: 6 }} />
              LIVE · {poisonedCount} POISONED
            </div>
          )}
          <div className="flex items-center gap-2" style={{
            background: 'rgba(255,255,255,0.05)',
            border: '1px solid var(--glass-border)',
            borderRadius: 99,
            padding: '4px 10px',
            fontSize: 11,
            color: 'var(--text-secondary)',
          }}>
            Scroll to zoom · Drag to pan
          </div>
        </div>
      </div>

      {/* SVG Container */}
      <div ref={containerRef} style={{ width: '100%', position: 'relative' }}>
        <svg ref={svgRef} style={{ width: '100%', borderRadius: 10, display: 'block' }} />
        {/* Tooltip */}
        <div
          ref={tooltipRef}
          className="tooltip-popup"
          style={{ display: 'none', position: 'absolute' }}
        />
      </div>

      {/* Legend */}
      <div className="flex items-center gap-4" style={{ marginTop: 14, flexWrap: 'wrap' }}>
        <div className="flex items-center gap-2">
          <svg width="12" height="12">
            <circle cx="6" cy="6" r="5" fill="#45B7D1" opacity="0.8" />
          </svg>
          <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Clean States ({totalCount - poisonedCount})</span>
        </div>
        <div className="flex items-center gap-2">
          <svg width="12" height="12">
            <circle cx="6" cy="6" r="5" fill="#FF6B6B" opacity="0.8" />
          </svg>
          <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Poisoned States ({poisonedCount})</span>
        </div>
        <div className="flex items-center gap-2">
          <svg width="18" height="10">
            <line x1="0" y1="5" x2="18" y2="5" stroke="rgba(108,99,255,0.5)" strokeWidth="1.5" strokeDasharray="3 2" />
          </svg>
          <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Decision Boundary</span>
        </div>
        {attackActive && (
          <div style={{ marginLeft: 'auto', fontSize: 12, color: 'var(--color-accent-attack)' }}>
            ⚠ Imagination poisoning active — {((poisonedCount / totalCount) * 100).toFixed(1)}% contaminated
          </div>
        )}
      </div>
    </div>
  );
}
