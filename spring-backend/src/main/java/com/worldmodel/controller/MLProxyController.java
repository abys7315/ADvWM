package com.worldmodel.controller;

import com.worldmodel.client.PythonMLClient;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.messaging.simp.SimpMessagingTemplate;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.web.bind.annotation.*;
import reactor.core.publisher.Mono;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

@RestController
@RequestMapping("/api")
public class MLProxyController {

    private final PythonMLClient mlClient;
    private final SimpMessagingTemplate messagingTemplate;
    private String activeJobId = null;

    @Autowired
    public MLProxyController(PythonMLClient mlClient, SimpMessagingTemplate messagingTemplate) {
        this.mlClient = mlClient;
        this.messagingTemplate = messagingTemplate;
    }

    @PostMapping("/attack/start")
    public Mono<Map> startAttack(@RequestBody Map<String, Object> request) {
        return mlClient.startAttack(request).doOnNext(response -> {
            if (response != null && response.containsKey("job_id")) {
                activeJobId = (String) response.get("job_id");
            }
        });
    }

    @GetMapping("/attack/status/{jobId}")
    public Mono<Map> getAttackStatus(@PathVariable String jobId) {
        return mlClient.getAttackStatus(jobId);
    }

    @PostMapping("/defense/activate")
    public Mono<Map> activateDefense(@RequestBody Map<String, Object> request) {
        return mlClient.activateDefense(request);
    }

    @GetMapping("/latent/data")
    public Mono<Map> getLatentData() {
        return mlClient.getLatentData();
    }

    @GetMapping("/metrics/summary")
    public Mono<Map> getMetricsSummary() {
        return mlClient.getMetricsSummary();
    }

    @GetMapping("/performance/timeline")
    public Mono<Map> getPerformanceTimeline() {
        return mlClient.getPerformanceTimeline();
    }

    @Scheduled(fixedRate = 2000)
    public void broadcastMetrics() {
        if (activeJobId != null) {
            mlClient.getAttackStatus(activeJobId).subscribe(status -> {
                messagingTemplate.convertAndSend("/topic/metrics", status);
                if (status != null && "completed".equals(status.get("status"))) {
                    activeJobId = null; // stop broadcasting once completed
                }
            }, error -> {
                // Handle error or stop
            });
        }
    }
}
