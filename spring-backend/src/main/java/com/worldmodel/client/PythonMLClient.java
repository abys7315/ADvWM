package com.worldmodel.client;

import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;

import java.util.Map;

@Service
public class PythonMLClient {

    private final WebClient webClient;

    public PythonMLClient() {
        this.webClient = WebClient.builder()
                .baseUrl("http://localhost:8000")
                .build();
    }

    public Mono<Map> startAttack(Map<String, Object> request) {
        return webClient.post()
                .uri("/attack/start")
                .bodyValue(request)
                .retrieve()
                .bodyToMono(Map.class);
    }

    public Mono<Map> getAttackStatus(String jobId) {
        return webClient.get()
                .uri("/attack/status/" + jobId)
                .retrieve()
                .bodyToMono(Map.class);
    }

    public Mono<Map> activateDefense(Map<String, Object> request) {
        return webClient.post()
                .uri("/defense/activate")
                .bodyValue(request)
                .retrieve()
                .bodyToMono(Map.class);
    }

    public Mono<Map> getLatentData() {
        return webClient.get()
                .uri("/latent/data")
                .retrieve()
                .bodyToMono(Map.class);
    }

    public Mono<Map> getMetricsSummary() {
        return webClient.get()
                .uri("/metrics/summary")
                .retrieve()
                .bodyToMono(Map.class);
    }

    public Mono<Map> getPerformanceTimeline() {
        return webClient.get()
                .uri("/performance/timeline")
                .retrieve()
                .bodyToMono(Map.class);
    }
}
