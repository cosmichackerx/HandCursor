# Contributing

Bug reports, ideas and pull requests are welcome.

- **Something isn't working?** [Open an issue](https://github.com/cosmichackerx/HandCursor/issues/new/choose). Your Windows version, camera and the gesture you tried help most.
- **Question or idea?** Start a [discussion](https://github.com/cosmichackerx/HandCursor/discussions).

## Change the code

```powershell
git clone https://github.com/cosmichackerx/HandCursor.git
cd HandCursor
py -3.15 -m pip install -r requirements.txt
py -3.15 main.py
```

Run the tests before you open a pull request. They use simulated hands, so you don't need a camera:

```powershell
py -3.15 -m unittest discover -s tests
```

If you change how a gesture works, add a test for it in `tests/` and try it with a real hand too. GitHub tests and builds every pull request.
