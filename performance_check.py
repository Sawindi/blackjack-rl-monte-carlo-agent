from game_environment import BJGameEnvironment


def EvaluateBJPolicyPerformance(
    bjPolicy,
    totalEvaluationEpisodes=100000
):
    """
    Tests a policy over many Blackjack episodes to measure overall performance.

    Returns:
    - Win rate
    - Loss rate
    - Draw rate
    - Average reward
    """

    bjEnvironment = BJGameEnvironment()

    totalWins = 0
    totalLosses = 0
    totalDraws = 0
    cumulativeReward = 0

    # Run many test games to get reliable performance results
    for episodeNumber in range(totalEvaluationEpisodes):

        currentBJState = bjEnvironment.StartNewBJGame()

        isBJEpisodeFinished = False

        # Play one full episode using the given policy
        while not isBJEpisodeFinished:

            # Default action is Hit if state is missing
            selectedBJAction = bjPolicy.get(
                currentBJState,
                1
            )

            nextBJState, bjEpisodeRewardValue, isBJEpisodeFinished = (
                bjEnvironment.ExecuteBJPlayerAction(
                    selectedBJAction
                )
            )

            currentBJState = nextBJState

        # Track total reward across all episodes
        cumulativeReward += bjEpisodeRewardValue

        # Count final game outcomes
        if bjEpisodeRewardValue == 1:
            totalWins += 1
        elif bjEpisodeRewardValue == -1:
            totalLosses += 1
        else:
            totalDraws += 1

    # Convert totals into performance rates
    winRate = totalWins / totalEvaluationEpisodes
    lossRate = totalLosses / totalEvaluationEpisodes
    drawRate = totalDraws / totalEvaluationEpisodes
    averageReward = cumulativeReward / totalEvaluationEpisodes

    return {
        "Win Rate": winRate,
        "Loss Rate": lossRate,
        "Draw Rate": drawRate,
        "Average Reward": averageReward
    }