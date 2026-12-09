"""Provide a progress logger with timestamps and nested step timing."""

import contextlib
import time
from collections.abc import Generator
from datetime import datetime


def _format_duration(seconds: float) -> str:
    """
    Format a duration as ``HH:MM:SS.ffff``.

    Parameters
    ----------
    seconds : float
        The duration in seconds.

    Returns
    -------
    str
        The formatted duration (hours may exceed 24).
    """
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:07.4f}"


class _Step:
    """
    Record details of a step in progress, used by :meth:`_ProgressLogger.step`.

    Parameters
    ----------
    end : str
        Text of the message logged when the step ends (the duration is appended).
    """

    end: str
    annotation: str

    def __init__(self, end: str) -> None:
        self.end = end
        self.annotation = ""
        return


class _ProgressLogger:
    """
    Log progress messages with timestamps and indentation.

    Nested steps are also supported.

    Each message is prefixed with the wall-clock time and indented according to how
    deeply nested the step is within enclosing steps. All messages are recorded in
    :attr:`records`, and printed unless ``quiet``.

    Separately, a record of the configuration and the operations carried out (e.g. calls
    of methods) is kept, without timestamps, in :attr:`operations`. The full log
    (:meth:`full_log`) lists these first, after a timestamped opening message, followed
    by the timestamped messages.

    Parameters
    ----------
    indent : str
        Indentation added for each level of nesting.

    Attributes
    ----------
    records : list
        All messages logged, as they were (or would have been) printed.

    operations : list
        Records of the configuration and operations, line by line.
    """

    records: list[str]
    operations: list[str]

    def __init__(self, indent: str = "  ") -> None:
        self._indent = indent
        self._depth = 0
        self.records = []
        self.operations = []
        self._title = ""  # timestamped opening message, empty until opened
        self._opened_at = ""
        return

    @staticmethod
    def _timestamp() -> str:
        """
        Get the current wall-clock time, formatted to prefix messages.

        Returns
        -------
        str
            The time, as ``[HH:MM:SS]``.
        """
        return datetime.now().strftime("[%H:%M:%S]")

    def open(self, title: str, *operations: str, quiet: bool = False) -> None:
        """
        Start the log with a title and the record of the configuration.

        Prints (unless ``quiet``) the timestamped title, the heading of the record of the
        configuration, the given records of the configuration (without timestamps), and
        the heading of the timestamped messages that follow. Operations recorded later
        are added to the record in the full log (see :meth:`full_log`), not printed.

        Parameters
        ----------
        title : str
            The opening message.

        *operations : str
            Lines of the record of the configuration.

        quiet : bool
            If ``True``, record without printing.
        """
        self._opened_at = self._timestamp()
        self._title = f"{self._opened_at} {title}"
        self.operations.extend(operations)
        if not quiet:
            print(
                self._title,
                f"{self._opened_at} CONFIGURATION RECORD",
                *operations,
                f"{self._opened_at} LOG MESSAGES",
                sep="\n",
            )
        return

    def record_operation(self, *lines: str) -> None:
        """
        Add lines to the record of the configuration and operations (not printed).

        Parameters
        ----------
        *lines : str
            The lines of the record.
        """
        self.operations.extend(lines)
        return

    def withdraw_operation(self, *lines: str) -> None:
        """
        Remove the latest lines added to the record of configuration and operations.

        Parameters
        ----------
        *lines : str
            The lines, which must be the latest lines of the record.
        """
        assert self.operations[len(self.operations) - len(lines) :] == list(lines)
        del self.operations[len(self.operations) - len(lines) :]
        return

    def full_log(self) -> str:
        """
        Get the full log.

        Returns
        -------
        str
            The opening message, the record of the configuration and operations, and
            the timestamped messages, one per line.
        """
        if not self._title:  # not opened, only messages
            return "\n".join(self.records)
        return "\n".join(
            [
                self._title,
                f"{self._opened_at} CONFIGURATION AND OPERATIONS RECORD",
                *self.operations,
                f"{self._opened_at} LOG MESSAGES",
                *self.records,
            ]
        )

    def message(self, *lines: str, quiet: bool = False, extra_indent: int = 0) -> None:
        """
        Log one or more messages, one per line.

        Parameters
        ----------
        *lines : str
            The messages.

        quiet : bool
            If ``True``, record the messages without printing them.

        extra_indent : int
            Additional levels of indentation (e.g. to show details below a message).
        """
        timestamp = self._timestamp()
        prefix = self._indent * (self._depth + extra_indent)
        for line in lines:
            record = f"{timestamp} {prefix}{line}"
            self.records.append(record)
            if not quiet:
                print(record)
        return

    @contextlib.contextmanager
    def step(
        self, start: str, end: str, quiet: bool = False
    ) -> Generator[_Step, None, None]:
        """
        Log the start and end (with duration) of a step, indenting messages within.

        The message logged at the end of the step can be changed within the step by
        setting the ``end`` attribute of the yielded object, and further details can
        be appended after the duration by setting its ``annotation`` attribute.

        Parameters
        ----------
        start : str
            Message logged at the start of the step.

        end : str
            Message logged at the end of the step (the duration is appended).

        quiet : bool
            If ``True``, record the messages without printing them.

        Yields
        ------
        _Step
            Details of the step that can be modified while it is in progress.
        """
        self.message(start, quiet=quiet)
        step = _Step(end)
        self._depth += 1
        start_time = time.perf_counter()
        try:
            yield step
        finally:
            # restore indentation even if the step fails (then no end message is logged)
            self._depth -= 1
        elapsed = _format_duration(time.perf_counter() - start_time)
        annotation = f" {step.annotation}" if step.annotation else ""
        self.message(f"{step.end}, took {elapsed}{annotation}", quiet=quiet)
        return
