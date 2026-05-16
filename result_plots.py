import numpy as np
import matplotlib.pyplot as plt
import os


def PlotTrainingRewardConvergence(
    exploringStartsRewards,
    onPolicyRewards,
    smoothingWindow=5000
):
    """
    Plots the smoothed reward history for both agents.
    This helps show how learning changes over time.
    """

    def CalculateMovingAverage(rewardData, windowSize):
        # Smooth rewards so the graph is easier to read
        return np.convolve(
            rewardData,
            np.ones(windowSize) / windowSize,
            mode="valid"
        )

    exploringStartsSmoothedRewards = CalculateMovingAverage(
        exploringStartsRewards,
        smoothingWindow
    )

    onPolicySmoothedRewards = CalculateMovingAverage(
        onPolicyRewards,
        smoothingWindow
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        exploringStartsSmoothedRewards,
        label="Monte Carlo Exploring Starts"
    )

    plt.plot(
        onPolicySmoothedRewards,
        label="On-Policy First-Visit MC"
    )

    plt.xlabel("Training Episodes")
    plt.ylabel("Average Reward")
    plt.title("Blackjack Monte Carlo Training Convergence")
    plt.legend()

    plt.grid(True)

    # Create assets folder if it does not already exist
    os.makedirs("assets", exist_ok=True)

    plt.savefig(
        "assets/training_convergence.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    

def GeneratePolicyGrid(bjPolicy, usableAceStatus):
    """
    Converts a learned policy into a grid for heatmap plotting.
    """

    policyGrid = np.zeros((10, 10))

    # Rows = player total from 12 to 21
    # Columns = dealer visible card from 1 to 10
    for playerBJTotal in range(12, 22):
        for dealerVisibleBJCard in range(1, 11):

            currentBJState = (
                playerBJTotal,
                dealerVisibleBJCard,
                usableAceStatus
            )

            # Default to Hit if the state is missing
            selectedAction = bjPolicy.get(currentBJState, 1)

            policyGrid[playerBJTotal - 12, dealerVisibleBJCard - 1] = selectedAction

    return policyGrid


def PlotBJPolicyHeatmap(
    bjPolicy,
    usableAceStatus,
    algorithmName="Monte Carlo Policy"
):
    """
    Plots the learned Hit/Stick decisions as a heatmap.
    """

    policyGrid = GeneratePolicyGrid(
        bjPolicy,
        usableAceStatus
    )

    plt.figure(figsize=(10, 8))

    plt.imshow(
        policyGrid,
        cmap="coolwarm",
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(label="Action (0=Stick, 1=Hit)")

    plt.xticks(
        range(10),
        range(1, 11)
    )

    plt.yticks(
        range(10),
        range(12, 22)
    )

    aceTitle = "Usable Ace" if usableAceStatus else "No Usable Ace"

    plt.xlabel("Dealer Visible Card")
    plt.ylabel("Player Hand Total")
    plt.title(f"{algorithmName} - Blackjack Policy Heatmap ({aceTitle})")

    os.makedirs("assets", exist_ok=True)

    # Make file name safe by replacing spaces and dashes
    safeAlgorithmName = algorithmName.replace(" ", "_").replace("-", "_")
    aceStatusName = "usable_ace" if usableAceStatus else "no_usable_ace"

    plt.savefig(
        f"assets/{safeAlgorithmName}_{aceStatusName}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

def PlotBJValueFunction3D(
    stateActionValueTable,
    usableAceStatus,
    algorithmName="Monte Carlo"
):
    """
    Plots the value function as a 3D surface.

    For each state, the state value is estimated using the best action value from the Q-table.
    """


    playerTotals = np.arange(12, 22)
    dealerCards = np.arange(1, 11)

    dealerGrid, playerGrid = np.meshgrid(dealerCards, playerTotals)
    valueGrid = np.zeros(playerGrid.shape)

    # Fill the value grid with the best Q-value for each state
    for rowIndex, playerBJTotal in enumerate(playerTotals):
        for columnIndex, dealerVisibleBJCard in enumerate(dealerCards):

            currentBJState = (
                playerBJTotal,
                dealerVisibleBJCard,
                usableAceStatus
            )

            actionValues = stateActionValueTable[currentBJState]

            # V(s) = max over Q(s, a)
            valueGrid[rowIndex, columnIndex] = np.max(actionValues)

    figure = plt.figure(figsize=(12, 8))
    axis = figure.add_subplot(111, projection="3d")

    axis.plot_surface(
        dealerGrid,
        playerGrid,
        valueGrid,
        cmap="viridis",
        edgecolor="none"
    )

    aceTitle = "Usable Ace" if usableAceStatus else "No Usable Ace"

    axis.set_xlabel("Dealer Visible Card")
    axis.set_ylabel("Player Hand Total")
    axis.set_zlabel("Estimated State Value")
    axis.set_title(f"{algorithmName} - 3D Value Function ({aceTitle})")

    os.makedirs("assets", exist_ok=True)

    safeAlgorithmName = algorithmName.replace(" ", "_").replace("-", "_")
    aceStatusName = "usable_ace" if usableAceStatus else "no_usable_ace"

    plt.savefig(
        f"assets/{safeAlgorithmName}_value_function_{aceStatusName}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()