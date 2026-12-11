from agent2048 import main as cli


def test_cli_quit(monkeypatch, capsys) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "q")
    cli.main()
    assert "Score:" in capsys.readouterr().out


def test_cli_invalid_restart_noop_then_quit(monkeypatch, capsys) -> None:
    from agent2048.core.board import Board
    from agent2048.core.game_state import GameState

    commands = iter(("bad", "a", "r", "q"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    monkeypatch.setattr(
        cli,
        "new_game",
        lambda _rng, _spawn: GameState(Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])),
    )
    cli.main()
    output = capsys.readouterr().out
    assert "Use W/A/S/D" in output
    assert "That move does not change" in output


def test_print_state_displays_empty_cells(capsys) -> None:
    from agent2048.core.board import Board
    from agent2048.core.game_state import GameState

    cli.print_state(GameState(Board([[0] * 4 for _ in range(4)])))
    assert "." in capsys.readouterr().out


def test_cli_ai_makes_a_move(monkeypatch, capsys) -> None:
    from agent2048.core.board import Board
    from agent2048.core.game_state import GameState

    commands = iter(("ai", "q"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    monkeypatch.setattr(
        cli,
        "new_game",
        lambda _rng, _spawn: GameState(Board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])),
    )
    cli.main()
    assert "AI chooses" in capsys.readouterr().out
