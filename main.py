from monte_carlo_methods import (
    TrainBJMonteCarloExploringStarts,
    TrainBJOnPolicyFirstVisitMonteCarlo
)

from result_plots import (
    PlotTrainingRewardConvergence,
    PlotBJPolicyHeatmap,
    PlotBJValueFunction3D
)

from performance_check import EvaluateBJPolicyPerformance

from baseline_policy import CreateSimpleBJBaselinePolicy

def main():
    # Number of episodes used to train both Monte Carlo agents
    totalTrainingEpisodes = 500000      # tested using 100000, 300000, 500000

    print("Training Monte Carlo Exploring Starts Agent...")
    exploringStartsPolicy, exploringStartsQValues, exploringStartsRewards = (
        TrainBJMonteCarloExploringStarts(totalTrainingEpisodes)
    )

    print("Training On-Policy First-Visit Monte Carlo Agent...")
    onPolicyMCPolicy, onPolicyMCQValues, onPolicyMCRewards = (
        TrainBJOnPolicyFirstVisitMonteCarlo(totalTrainingEpisodes)  # Tested using different epsilon values (explorationRate = 0.05, 0.10, 0.30)
    )

    print("\nTraining Complete.")
    print("Exploring Starts Episodes:", len(exploringStartsRewards))
    print("On-Policy MC Episodes:", len(onPolicyMCRewards))

    # Quick check using one example Blackjack state
    print("\nSample Learned Policy State:")
    sampleState = (20, 10, False)

    print(
        "Exploring Starts Action:",
        exploringStartsPolicy.get(sampleState, "N/A")
    )

    print(
        "On-Policy MC Action:",
        onPolicyMCPolicy.get(sampleState, "N/A")
    )

    print("\nGenerating performance plots...")

    # Plot training reward comparison
    PlotTrainingRewardConvergence(
        exploringStartsRewards,
        onPolicyMCRewards
    )

    # Plot learned policies for both ace conditions
    PlotBJPolicyHeatmap(
        exploringStartsPolicy,
        usableAceStatus=False,
        algorithmName="Exploring Starts"
    )

    PlotBJPolicyHeatmap(
        exploringStartsPolicy,
        usableAceStatus=True,
        algorithmName="Exploring Starts"
    )

    PlotBJPolicyHeatmap(
        onPolicyMCPolicy,
        usableAceStatus=False,
        algorithmName="On-Policy First-Visit MC"
    )

    PlotBJPolicyHeatmap(
        onPolicyMCPolicy,
        usableAceStatus=True,
        algorithmName="On-Policy First-Visit MC"
    )
  
    # Plot value functions learned from Q-values
    PlotBJValueFunction3D(
        exploringStartsQValues,
        usableAceStatus=False,
        algorithmName="Exploring Starts"
    )

    PlotBJValueFunction3D(
        exploringStartsQValues,
        usableAceStatus=True,
        algorithmName="Exploring Starts"
    )

    PlotBJValueFunction3D(
        onPolicyMCQValues,
        usableAceStatus=False,
        algorithmName="On-Policy First-Visit MC"
    )

    PlotBJValueFunction3D(
        onPolicyMCQValues,
        usableAceStatus=True,
        algorithmName="On-Policy First-Visit MC"
    )

    # Evaluate Exploring Starts agent
    print("\nEvaluating Exploring Starts Policy...")
    exploringStartsPerformance = EvaluateBJPolicyPerformance(
        exploringStartsPolicy
    )

    print("Exploring Starts Results:")
    for metricName, metricValue in exploringStartsPerformance.items():
        print(f"{metricName}: {metricValue:.4f}")

    # Evaluate On-Policy Monte Carlo agent
    print("\nEvaluating On-Policy MC Policy...")
    onPolicyPerformance = EvaluateBJPolicyPerformance(
        onPolicyMCPolicy
    )

    print("On-Policy MC Results:")
    for metricName, metricValue in onPolicyPerformance.items():
        print(f"{metricName}: {metricValue:.4f}")

    # Evaluate simple baseline policy for comparison
    print("\nEvaluating Simple Baseline Policy...")
    simpleBaselinePolicy = CreateSimpleBJBaselinePolicy()

    baselinePerformance = EvaluateBJPolicyPerformance(simpleBaselinePolicy)

    print("Simple Baseline Results:")
    for metricName, metricValue in baselinePerformance.items():
        print(f"{metricName}: {metricValue:.4f}")


if __name__ == "__main__":
    main()