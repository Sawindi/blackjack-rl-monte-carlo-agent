import random


def GenerateRandomBJCard():
    """
    Returns a random card value from an infinite Blackjack deck.
    Face cards => 10
    Ace => 1
    """
    bjCardDeck = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]
    return random.choice(bjCardDeck)


def GenerateInitialBJHand():
    """
    Generates an initial two-card hand for player/ dealer.
    """
    return [GenerateRandomBJCard(), GenerateRandomBJCard()]


def CheckForUsableBJAce(currentBJHandCards):
    """
    Checks if the hand contains an ace that can be used as 11 without busting.
    """
    return 1 in currentBJHandCards and sum(currentBJHandCards) + 10 <= 21


def CalculateBJHandTotal(currentBJHandCards):
    """
    Calculates the best possible Blackjack hand total.
    If a usable Ace exists, it adds 10 so Ace becomes 11 instead of 1.
    """
    bjHandTotalValue = sum(currentBJHandCards)

    if CheckForUsableBJAce(currentBJHandCards):
        return bjHandTotalValue + 10

    return bjHandTotalValue


def CheckIfBJHandIsBust(currentBJHandCards):
    """
    Checks whether the hand total exceeds 21. Returns True if hand exceeds 21.
    """
    return CalculateBJHandTotal(currentBJHandCards) > 21


def CalculateFinalBJScore(currentBJHandCards):
    """
    Returns final score.
    A bust hand is treated as score 0 for comparison.
    """
    if CheckIfBJHandIsBust(currentBJHandCards):
        return 0

    return CalculateBJHandTotal(currentBJHandCards)


def CompareBJGameScores(playerScoreValue, dealerScoreValue):
    """
    Compares player and dealer scores.

    Returns:
        1  => Player wins
       -1  => Dealer wins
        0  => Draw
    """
    if playerScoreValue > dealerScoreValue:
        return 1
    elif playerScoreValue < dealerScoreValue:
        return -1
    else:
        return 0


class BJGameEnvironment:
    """
    Custom Blackjack game environment for Monte Carlo reinforcement learning.

    Action space:
        0 = Stick
        1 = Hit

    State Representation:
        (
            player hand total,
            dealer visible card,
            usable ace status
        )
    
    Reward: 
        +1 = player win
        -1 = player loss
        0 = draw or non-terminal step

    """

    def __init__(self):
        # These lists store the player's and dealer's current cards.
        self.playerBJHand = []
        self.dealerBJHand = []

    def StartNewBJGame(self):
        """
        Starts a normal blackjack episode.
        The player's hand is forced to at least 12 because decisions below 12, the player can hit without risk of busting.
        """
        self.playerBJHand = GenerateInitialBJHand()
        self.dealerBJHand = GenerateInitialBJHand()

        # Keep drawing until player reaches the meaningful decision range.
        while CalculateBJHandTotal(self.playerBJHand) < 12:
            self.playerBJHand.append(GenerateRandomBJCard())

        return self.RetrieveCurrentBJState()

    def StartExploringStartsBJGame(self):
        """
        Starts an episode from a randomly selected valid state.

        This supports Monte Carlo Exploring Starts by allowing the agent to experience a wider range of state-action combinations.
        """
        randomPlayerBJTotal = random.randint(12, 21)
        randomDealerVisibleBJCard = random.randint(1, 10)
        playerHasUsableBJAce = random.choice([True, False])

        # Construct a hand that matches the sampled player total.
        if playerHasUsableBJAce:
            self.playerBJHand = [1, randomPlayerBJTotal - 11]
        else:
            self.playerBJHand = [randomPlayerBJTotal]

        # Dealer has one visible card and one hidden card.
        self.dealerBJHand = [
            randomDealerVisibleBJCard,
            GenerateRandomBJCard()
        ]

        return self.RetrieveCurrentBJState()

    def RetrieveCurrentBJState(self):
        """
        Returns the current state used by the learning algorithms.
        """
        return (
            CalculateBJHandTotal(self.playerBJHand),
            self.dealerBJHand[0],
            CheckForUsableBJAce(self.playerBJHand)
        )

    def ExecuteBJPlayerAction(self, selectedBJPlayerAction):
        """
        Applies the player's selected action to the environment.

        Parameters:
            selectedBJPlayerAction:
                0 = Stick
                1 = Hit

        Returns:
            nextBJState,
            bjEpisodeRewardValue,
            isBJEpisodeFinished
        """

        # Action 1: Hit(player draws one more card.)
        if selectedBJPlayerAction == 1:
            self.playerBJHand.append(
                GenerateRandomBJCard()
            )

            # If the player busts, the episode ends immediately with loss.
            if CheckIfBJHandIsBust(self.playerBJHand):
                return (
                    self.RetrieveCurrentBJState(),
                    -1,
                    True
                )

            # If not bust, the episode continues with no immediate reward.
            return (
                self.RetrieveCurrentBJState(),
                0,
                False
            )

        # Action 0: Stick (the player stops and dealer plays.)
        else:
            # Dealer draws until reaching at least 17.
            while CalculateBJHandTotal(self.dealerBJHand) < 17:
                self.dealerBJHand.append(
                    GenerateRandomBJCard()
                )

            playerFinalBJScore = CalculateFinalBJScore(
                self.playerBJHand
            )

            dealerFinalBJScore = CalculateFinalBJScore(
                self.dealerBJHand
            )

            bjEpisodeRewardValue = CompareBJGameScores(
                playerFinalBJScore,
                dealerFinalBJScore
            )

            return (
                self.RetrieveCurrentBJState(),
                bjEpisodeRewardValue,
                True
            )
        
if __name__ == "__main__":
    # Simple test to confirm that state transitions work correctly.
    bjEnvironment = BJGameEnvironment()

    currentBJState = bjEnvironment.StartNewBJGame()
    print("Starting BJ State:", currentBJState)
    print("Player Hand:", bjEnvironment.playerBJHand)
    print("Dealer Hand:", bjEnvironment.dealerBJHand)

    nextBJState, bjReward, bjFinished = bjEnvironment.ExecuteBJPlayerAction(1)
    print("After Hit:")
    print("Next State:", nextBJState)
    print("Reward:", bjReward)
    print("Finished:", bjFinished)
    print("Player Hand:", bjEnvironment.playerBJHand)