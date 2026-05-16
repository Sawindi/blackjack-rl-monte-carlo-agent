def CreateSimpleBJBaselinePolicy():
    """
    Creates a simple fixed baseline policy.

    Strategy:
    Stick if player total is 20 or 21.
    Hit otherwise.

    This is used as a comparison point against the Monte Carlo learning agents.
    """

    baselineBJPolicy = {}

    # Loop through every possible Blackjack state
    for playerBJTotal in range(12, 22):
        for dealerVisibleBJCard in range(1, 11):
            for usableAceStatus in [True, False]:

                currentBJState = (
                    playerBJTotal,
                    dealerVisibleBJCard,
                    usableAceStatus
                )

                # Conservative baseline strategy
                if playerBJTotal >= 20:
                    baselineBJPolicy[currentBJState] = 0  # Stick
                else:
                    baselineBJPolicy[currentBJState] = 1  # Hit

    return baselineBJPolicy