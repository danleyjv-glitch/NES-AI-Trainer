from __future__ import annotations

import time
from dataclasses import dataclass, field

from computer_agent.agent.loop import AgentLoop
from computer_agent.environment.powershell import PowerShellExecutor, PowerShellResult
from computer_agent.config import AgentConfig
from computer_agent.evaluation.metrics import compute_metrics


@dataclass(frozen=True)
class Benchmark:
    name: str
    task: str
    verification_command: str
    expected_output_contains: str = ""
    max_steps: int = 50


@dataclass
class BenchmarkResult:
    benchmark: Benchmark
    passed: bool
    steps_taken: int
    time_elapsed: float
    metrics: dict[str, float] = field(default_factory=dict)
    verification_output: str = ""


@dataclass
class BenchmarkReport:
    results: list[BenchmarkResult]

    @property
    def success_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    @property
    def avg_steps(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.steps_taken for r in self.results) / len(self.results)

    @property
    def avg_time(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.time_elapsed for r in self.results) / len(self.results)


BUILTIN_BENCHMARKS = [
    Benchmark(
        name="create_folder",
        task="Create a folder named test_agent_folder on the Desktop",
        verification_command="Test-Path $env:USERPROFILE\\Desktop\\test_agent_folder",
        expected_output_contains="True",
    ),
    Benchmark(
        name="list_processes",
        task="List all running processes and save to a file called processes.txt on the Desktop",
        verification_command="Test-Path $env:USERPROFILE\\Desktop\\processes.txt",
        expected_output_contains="True",
    ),
    Benchmark(
        name="open_notepad",
        task="Open Notepad",
        verification_command="Get-Process notepad -ErrorAction SilentlyContinue | Select-Object -First 1 Name",
        expected_output_contains="notepad",
    ),
    Benchmark(
        name="get_ip_address",
        task="Get the system IP address and display it",
        verification_command="(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {$_.InterfaceAlias -ne 'Loopback'} | Select-Object -First 1).IPAddress",
        expected_output_contains=".",
    ),
    Benchmark(
        name="system_info",
        task="Display basic system information including OS version and hostname",
        verification_command="$env:COMPUTERNAME",
        expected_output_contains="",
    ),
]


class BenchmarkSuite:
    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self._ps = PowerShellExecutor(
            self.config, confirm_callback=lambda cmd: True
        )

    def run_all(
        self,
        agent_loop: AgentLoop,
        benchmarks: list[Benchmark] | None = None,
    ) -> BenchmarkReport:
        benchmarks = benchmarks or BUILTIN_BENCHMARKS
        results: list[BenchmarkResult] = []

        for bench in benchmarks:
            start = time.time()
            original_max = agent_loop.config.max_steps_per_task
            agent_loop.config.max_steps_per_task = bench.max_steps

            step_results = agent_loop.run(bench.task)
            elapsed = time.time() - start

            agent_loop.config.max_steps_per_task = original_max

            verify_result = self._ps.execute(
                bench.verification_command, require_confirmation=False
            )
            output = verify_result.stdout.strip()
            passed = bench.expected_output_contains in output if bench.expected_output_contains else verify_result.return_code == 0

            metrics = compute_metrics(step_results)

            results.append(BenchmarkResult(
                benchmark=bench,
                passed=passed,
                steps_taken=len(step_results),
                time_elapsed=elapsed,
                metrics=metrics,
                verification_output=output,
            ))

        return BenchmarkReport(results=results)
