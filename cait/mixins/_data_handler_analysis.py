import warnings
from collections import Counter
from typing import List, Optional, Tuple, Union

import h5py
import numpy as np
from deprecation import deprecated
from scipy.stats import norm
from tqdm.auto import tqdm

import cait.versatile as vai

from ..calibration import PulserModel, light_yield_correction
from ..cuts import controlpulse_stability, rate_cut, testpulse_stability
# Imported from the submodule (not via 'vai') because it is used as a default
# argument, i.e. evaluated while 'cait.versatile' may still be initializing.
from ..versatile.analysisobjects.aggregation import (Aggregation,
                                                     AggSlidingMedian)

# -----------------------------------------------------------
# CLASS
# -----------------------------------------------------------

class AnalysisMixin(object):
    """
    A Mixin to the DataHandler class with methods for the typical raw data analysis.
    """

    def calc_resolution(self,
                        ph_intervals: list,
                        pec_factors: list = None,
                        fit_gauss: bool = True,
                        of_filter: bool = False,
                        sev_fit: bool = False,
                        use_tp: bool = False,
                        ):
        """
        This function calculates the resolution of a detector from the testpulses or from simulated events.

        The pulse height intervals need to include only one low-energetic peak in the spectrum.
        Calculation can take a gauss fit of the peak or take the sample std deviation.
        The pulse height can be determined with the raw pulse height, the pulse height after filtering with the
        optimum filter and as estimation with an standard event fit. To use the raw pulse height on simulated events,
        set the bool arguments of_filter, sev_fit and use_tp all to false.

        This method is described in "CRESST Collaboration, First results from the CRESST-III low-mass dark matter program"
        (10.1103/PhysRevD.100.102002).

        :param ph_intervals: The upper and lower bounds of the peak in the pulse height spectrum to calculate
            the resolution.
        :type ph_intervals: list of float 2-tuples
        :param pec_factors: The PEC factor in keV for each channel to calculate the resolution in energy. This is the
            linearization of
            the energy calibration, calculated by dividing the energy of the calibration peak by its height in Volt.
            Multiplication of a volt pulse height with this factor gives a rough estimation of the recoil energy. The
            exact energy calibration uses an energy-dependent PEC factor. If this argument is None, the output is in mV
            instead.
        :type pec_factors: list of floats or None
        :param fit_gauss: If this argument is true, the width of the peak is estimated with a gauss fit rather than with
            the sample standard deviation.
        :type fit_gauss: bool
        :param of_filter: If this argument is true, the filtered pulse height is taken for the energy estimation.
            This option is prioritized against sev_fit.
        :type of_filter: bool
        :param sev_fit: If this argument is true, the standard event fit is taken for the pulse height estimation.
        :type sev_fit: bool
        :param use_tp: If this argument is true, the raw pulse height of a test pulse is taken for the resolution
            estimation. This option is prioritized against of_filter and sev_fit.
        :type use_tp: bool
        :return: The calculated resolutions and the mean values of the peaks.
        :rtype: tuple of two numpy arrays

        >>> resolutions, mus = dh.calc_resolution(cpe_factors=[6, 12], ph_intervals=[(0.25,0.35), (0.25,0.35)], use_tp=True)
        Calculating resolution.
        Resolution channel 0: 13.197 eV (mean 1.747 keV, calculated with Testpulses)
        Resolution channel 1: 25.183 eV (mean 3.619 keV, calculated with Testpulses)
        """

        print('Calculating resolution.')

        with h5py.File(self.path_h5, 'r+') as h5:
            mus = []
            resolutions = []
            ph_intervals = np.array(ph_intervals)
            if ph_intervals.shape != (self.nmbr_channels, 2):
                raise KeyError('The shape of the ph intervals must be (self.nmbr_channels, 2)!')

            if of_filter and sev_fit:
                raise KeyError('Choose maximal one of of_filter or sev_fit!')

            for c in range(self.nmbr_channels):
                if use_tp:
                    tphs = np.array(h5['testpulses']['mainpar'])[c, :, 0]
                    tpas = np.array(h5['testpulses']['testpulseamplitude'])
                    if len(tpas.shape) > 1:
                        tpas = tpas[c]
                    naming = 'Testpulses'
                # choose the correct quantity for resolution calculation
                elif of_filter:
                    tphs = np.array(h5['events']['of_ph'])[c]
                    tpas = np.array(h5['events']['true_ph'])[c]
                    naming = 'Optimum Filter'
                elif sev_fit:
                    tphs = np.array(h5['events']['sev_fit_par'])[c, :, 0]
                    tpas = np.array(h5['events']['true_ph'])[c]
                    naming = 'Standard Event Fit'
                else:
                    tphs = np.array(h5['events']['mainpar'])[c, :, 0]
                    tpas = np.array(h5['events']['true_ph'])[c]
                    naming = 'Pulse Heights'

                tpas = tpas[tphs > ph_intervals[c][0]]
                tphs = tphs[tphs > ph_intervals[c][0]]
                tpas = tpas[tphs < ph_intervals[c][1]]
                tphs = tphs[tphs < ph_intervals[c][1]]

                true_ph = Counter(tpas).most_common(1)[0][0]
                tphs = tphs[tpas == true_ph]

                if fit_gauss:
                    mu, sigma = norm.fit(tphs)
                else:
                    mu = np.mean(tphs)
                    sigma = np.std(tphs)

                if pec_factors is not None:
                    mus.append(pec_factors[c] * mu)
                    resolutions.append(pec_factors[c] * mu / true_ph * sigma)

                    print('Resolution channel {}: {:.3} eV (mean {:.3} keV, calculated with {})'.format(c, resolutions[
                        c] * 1000,
                                                                                                        mus[c], naming))
                else:
                    mus.append(mu)
                    resolutions.append(mu / true_ph * sigma)

                    print('Resolution channel {}: {:.3} mV (mean {:.3} V, calculated with {})'.format(c, resolutions[
                        c] * 1000,
                                                                                                      mus[c], naming))
        return np.array(resolutions), np.array(mus)

    def calc_rate_cut(self,
                      interval: float = 10,
                      significance: float = 3,
                      min: float = 0,
                      max: float = 60,
                      intervals: list = None,
                      use_poisson=True,
                      group="events",
                      ):
        """
        Calculate a rate cut on the events.

        The rate cut assignes a bool value to each event, that tells if the event is in a region with normal or
        anomalous rate. For this, we measure the event rate in every interval (typically 10 minutes) and exclude
        intervals from the analysis with a rate that is not within a certain number of standard deviations of the
        average rate per interval. We exclude intervals with rate that exceed a certain maximal value or subceed a
        certain minimal value from the calculation of the average rate. This renders the calculation robust against
        intervals in which the TES is superconducting (no events) or triggers only in the noise, e.g. due to
        warming up of the cryostat.

        This method is described in "CRESST Collaboration, First results from the CRESST-III low-mass dark matter program"
        (10.1103/PhysRevD.100.102002).

        :param interval: The interval length in minutes that is compared.
        :type interval: float
        :param significance: Rates that are by more than this factor times the standard deviation of the
            rates away from the average rate are excluded.
        :type significance: float
        :param min: Rates that are lower than this value are excluded from the calculation of the average rate.
        :type min: float
        :param max: Rates that are higher than this value are excluded from the calculation of the average rate.
        :type max: float
        :param use_poisson: If this is activated (per default) we use the median and poisson confidence intervals instead
            of standard normal statistics.
        :type use_poisson: bool
        :param intervals: A list of the stable intervals, in hours. If this is handed, these intervals are used instead of
            calculating them from scratch. This is useful e.g. for the cut efficiency.
        :type intervals: list of 2-tuples
        :param group: Which group to apply the rate cut to. The values for the cut on the rate are always determined from the
            "events" group, while this argument allows one to apply the same rate cut to other datasets (e.g. for simulations).
        :type group: str
        """

        if intervals is not None:
            intervals = np.array(intervals) * 60  # now this is in minutes

        hours = self.get("events", "hours") * 60
        hours_cp = self.get("controlpulses", "hours") * 60 if self.exists("controlpulses", "hours") else None
        hours_tp = self.get("testpulses", "hours") * 60 if self.exists("testpulses", "hours") else None

        try:
            if group != "events":
                # Here we run the rate calculation, but replace the TP hours with the hours of
                # the group we want to apply the rate cut to, exploiting the way that test pulses are handled in `rate_cut`
                # (i.e. they are not used in the rate calculation, but the cut is still calculated for them).
                hours_grp = self[f"{group}/hours"] * 60
                _, _, flag_ev, _ = rate_cut(hours, hours_cp, hours_grp,
                                                            interval=interval, significance=significance, min=min, max=max,
                                                            use_poisson=use_poisson, intervals=intervals, )
                flag_cp = flag_tp = None
            else:
                flag_ev, flag_cp, flag_tp, intervals = rate_cut(hours, hours_cp, hours_tp,
                                                            interval=interval, significance=significance, min=min, max=max,
                                                            use_poisson=use_poisson, intervals=intervals, )

        except AssertionError:
            raise AttributeError('If you do not hand intervals, you need to have controul pulses included in the'
                                 'HDf5 file!')

        if intervals is not None:
            self.set(
                    "metainfo",
                    rate_stable = np.array(intervals)/60,
                    overwrite_existing = True,
                    )
        for g, f in zip([group, "controlpulses", "testpulses"], [flag_ev, flag_cp, flag_tp]):
            if f is not None:
                self.set(
                        g,
                        rate_cut = f,
                        dtype = bool,
                        overwrite_existing = True,
                        )


    def calc_stability(
            self,
            group: Union[str, List[str]],
            channel: int,
            cut_method: str = "sigma",
            bounds: Tuple[float, float] = (-3, 3),
            aggregation: Optional[Aggregation] = AggSlidingMedian(window=0.5, param_scale=1),
            *,
            x: Union[str, np.ndarray] = "controlpulses/hours",
            y: Union[str, np.ndarray] = "controlpulses/pulse_height",
            max_x_gap: float = np.inf,
            param_scale: float = 1,
            tag: str = "",
            preview: bool = False,
    ):
        """
        Determine stable and instable intervals from y-values (by default control pulse heights) over x-values (by default the hours of the control pulses), and flag the data in ``group`` accordingly. The flags are saved as dataset ``stability`` (or ``stability-<tag>``, see ``tag``) in ``group`` (``True`` for stable).

        This is a thin wrapper around :class:`vai.Stability <cait.versatile.Stability>`. Refer to its documentation for a description of how data points are judged and how instable intervals are determined. It replaces :func:`dh.calc_controlpulse_stability <cait.mixins.AnalysisMixin.calc_controlpulse_stability>` (deprecated).

        ``x`` and ``y`` can either be DataHandler datasets, specified as ``'<group>/<dataset>'`` strings (like in ``dh['<group>/<dataset>']``), or numpy arrays. Datasets with one row per channel (e.g. ``'controlpulses/pulse_height'``) are reduced to the row of ``channel``.

        To flag the data in ``group``, the stability is evaluated on the dataset **of the same name as** ``x`` in ``group``. E.g. for ``x='controlpulses/hours'``, the stability is evaluated on ``'<group>/hours'``. If ``x`` is a numpy array, it has to be in hours, and ``'<group>/hours'`` is used, too. If you need more specific behavior, use :class:`vai.Stability <cait.versatile.Stability>` directly.

        :param group: The group(s) whose data is flagged, e.g. ``'events'`` or ``['events', 'testpulses', 'controlpulses']``. The flags are saved to the dataset ``stability`` (or ``stability-<tag>``) of shape ``(nmbr_channels, N)`` in each group, in the row of ``channel``.
        :type group: Union[str, List[str]]
        :param channel: The channel of ``y`` (if ``y`` is a dataset with one row per channel) and the row of the ``stability`` dataset(s) which the flags are written to.
        :type channel: int
        :param cut_method: How data points are judged. One of ``'fixed'``, ``'quantile'`` or ``'sigma'``. See :class:`vai.Stability <cait.versatile.Stability>`. Defaults to ``'sigma'``.
        :type cut_method: str, optional
        :param bounds: Lower and upper bound used by ``cut_method``. See :class:`vai.Stability <cait.versatile.Stability>`. Defaults to ``(-3, 3)``, i.e. data points further than three (robustly estimated) standard deviations away from the trend are bad.
        :type bounds: Tuple[float, float], optional
        :param aggregation: How the y-values are aggregated over x (the trend which the data points are compared to). If None, the bounds apply to the y-values themselves. Notice that the aggregation has its own ``param_scale`` which has to fit the units of ``x``; a warning is issued if it differs from ``param_scale``. Defaults to a sliding median with a window of half an hour (for ``x`` in hours), i.e. ``vai.AggSlidingMedian(window=0.5, param_scale=1)``.
        :type aggregation: Optional[Aggregation], optional
        :param x: The x-values (in hours) of the data points, either as a ``'<group>/<dataset>'`` string or as numpy array. Defaults to ``'controlpulses/hours'``.
        :type x: Union[str, np.ndarray], optional
        :param y: The y-values of the data points, either as a ``'<group>/<dataset>'`` string or as numpy array. Defaults to ``'controlpulses/pulse_height'``.
        :type y: Union[str, np.ndarray], optional
        :param max_x_gap: Gaps between consecutive data points which are larger than this value (in hours, see ``param_scale``) are instable. Defaults to ``np.inf``, i.e. gaps are not considered.
        :type max_x_gap: float, optional
        :param param_scale: Conversion factor between ``max_x_gap`` and the units of ``x``. Defaults to 1, i.e. both are in hours.
        :type param_scale: float, optional
        :param tag: A string that is appended to the name of the output dataset (e.g. to keep several stability cuts side by side). This string is appended with a hyphen, i.e. for ``tag="abs"`` the flags are saved as ``stability-abs``. Defaults to an empty string, i.e. the flags are saved as ``stability``.
        :type tag: str, optional
        :param preview: If True, an interactive preview of the stability cut (see :func:`vai.Stability.preview <cait.versatile.Stability.preview>`) is returned and nothing is written to the DataHandler. Defaults to False.
        :type preview: bool, optional

        After calculation, a short summary (fraction of good data points, of stable time and of stable data per group) is printed.

        :return: The Stability object (e.g. to access the ``instable_intervals``, or to flag other data), or the preview widget if ``preview=True``.
        :rtype: Union[vai.Stability, ipywidgets.VBox]

        **Example:**

        .. code-block:: python

            import cait as ai
            import cait.versatile as vai

            dh = ai.DataHandler(...)

            # Preview the stability cut on the control pulses of channel 0 ...
            dh.calc_stability("events", 0, preview=True)

            # ... and flag events, testpulses and controlpulses once you are happy
            stability = dh.calc_stability(
                ["events", "testpulses", "controlpulses"],
                channel=0,
                cut_method="sigma",
                bounds=(-3, 3),
                aggregation=vai.AggSlidingMedian(window=0.5, param_scale=1),
                max_x_gap=0.5, # no control pulses for > 0.5 hours is instable
            )
            flag_stable = dh["events/stability", 0]

            # Instable intervals (in hours)
            stability.instable_intervals

            # Additionally require an absolute window of control pulse heights
            # (saved separately as 'stability-abs'), and combine both flags
            dh.calc_stability(
                "events",
                channel=0,
                cut_method="fixed",
                bounds=(1.1, 1.5),
                aggregation=None,
                tag="abs",
            )
            flag_stable = dh["events/stability", 0] & dh["events/stability-abs", 0]
        """
        groups = [group] if isinstance(group, str) else list(group)
        if not all(isinstance(g, str) for g in groups) or len(groups) == 0:
            raise TypeError(f"Input argument 'group' has to be a string or a non-empty list of strings. Got {group}.")
        if not 0 <= channel < self.nmbr_channels:
            raise ValueError(f"Input argument 'channel' has to be in [0, {self.nmbr_channels}). Got {channel}.")

        # Resolve x and y to 1D arrays. 'x_name' is the dataset which the stability
        # is evaluated on in the target groups (see docstring).
        x, x_name = self._resolve_stability_input(x, "x", channel)
        y, y_name = self._resolve_stability_input(y, "y", channel)
        x_name = "hours" if x_name is None else x_name
        if x.shape != y.shape:
            raise ValueError(f"Inputs 'x' and 'y' must have the same length. Got {x.size} and {y.size}.")

        # The aggregation's own param_scale (if any) should match the units of x, too.
        agg_scale = getattr(aggregation, "_init_kwargs", {}).get("param_scale")
        if agg_scale is not None and not np.isclose(agg_scale, param_scale):
            warnings.warn(f"The 'param_scale' of the aggregation ({agg_scale}) differs from the 'param_scale' of calc_stability ({param_scale}). Both should describe the units of 'x' (by default hours, i.e. 'param_scale=1').", UserWarning)

        # Load the x-values of all target groups before calculating anything, such
        # that missing datasets are reported right away.
        x_groups = {g: self._resolve_stability_input(f"{g}/{x_name}", "x", channel)[0] for g in groups}

        # Constructing the Stability object validates all cut arguments.
        stability = vai.Stability(
            x=x,
            y=y,
            cut_method=cut_method,
            aggregation=aggregation,
            bounds=bounds,
            max_x_gap=max_x_gap,
            param_scale=param_scale,
        )

        if preview:
            return stability.preview(xlabel=x_name, ylabel=y_name if y_name is not None else "y")

        # Short summary. Stable time is the data range minus the instable intervals
        # (both in units of x).
        x_range = np.max(x) - np.min(x)
        instable = np.sum(np.diff(stability.instable_intervals, axis=1))
        n_good = np.sum(stability.flag)
        print(f"Good data points: {n_good}/{x.size} ({100*n_good/x.size:.2f}%)")
        if x_range > 0:
            print(f"Stable {x_name}: {x_range - instable:.3f}/{x_range:.3f} ({100*(1 - instable/x_range):.2f}%)")

        # Flag and save
        for g, x_g in x_groups.items():
            flag = stability(x_g)
            print(f"Stable in group '{g}': {np.sum(flag)}/{flag.size} ({100*np.mean(flag) if flag.size else 0:.2f}%)")
            self.set(
                g,
                **{"stability" + (f"-{tag}" if tag else ""): flag},
                dtype=bool,
                n_channels=self.nmbr_channels,
                channel=channel,
                change_existing=True,
                overwrite_existing=True,
                write_to_virtual=False,
            )

        return stability

    def _resolve_stability_input(self, value: Union[str, np.ndarray], arg_name: str, channel: int):
        """
        Resolve an input of :func:`calc_stability` to a 1D array. Strings are interpreted as ``'<group>/<dataset>'`` and loaded from the DataHandler; datasets with one row per channel are reduced to the row of ``channel``. Arrays are used as they are.

        :param value: Dataset string or array.
        :type value: Union[str, np.ndarray]
        :param arg_name: Name of the argument (for error messages).
        :type arg_name: str
        :param channel: Channel to select for datasets with one row per channel.
        :type channel: int

        :return: The 1D data and the name of the dataset (None for arrays).
        :rtype: Tuple[np.ndarray, Optional[str]]
        """
        name = None
        if isinstance(value, str):
            parts = value.split("/")
            if len(parts) != 2 or not all(parts):
                raise ValueError(f"Input argument '{arg_name}' has to be of the form '<group>/<dataset>'. Got '{value}'.")
            if not self.exists(parts[0]):
                raise KeyError(f"Group '{parts[0]}' (from '{value}') does not exist in the DataHandler.")
            try:
                value = self.get(*parts)
            except KeyError:
                raise KeyError(f"Dataset '{value}' does not exist in the DataHandler.") from None
            name = parts[1]
            # One row per channel. The number of rows does not have to match
            # 'nmbr_channels' (e.g. if the data stems from a different file).
            if value.ndim == 2:
                if not channel < value.shape[0]:
                    raise IndexError(f"Channel {channel} is not available in dataset '{parts[0]}/{name}' of shape {value.shape}.")
                value = value[channel]

        value = np.asarray(value)
        if value.ndim != 1:
            raise ValueError(f"Input argument '{arg_name}' has to be one-dimensional (or a dataset with one row per channel). Got shape {value.shape}.")

        return value, name

    @deprecated(deprecated_in="1.4.0", removed_in="2.0.0", details="Use DataHandler.calc_stability() instead.")
    def calc_controlpulse_stability(self,
                                    channel: int, 
                                    significance: float = 3, 
                                    max_gap: float = 0.5, 
                                    lb: float = 0,
                                    ub: float = 100, 
                                    instable_iv: list = None,
                                    group: str = "events",
                                    ):
        """
        Do a stability cut on the control pulses.

        In the stability cut we assign a boolean value to each event, if it is within a stable region or not. Stable
        regions are defined as the interval between two stable control pulses. A control pulse is stable, if its height
        is within a certain number of standard deviations of the average control pulse height. Single outlying control
        pulses are ignored. Control pulse heights higher than a certain maximal value or lower than a certain minimal
        value are also ignored. If for a duration of more than a certain interval no control pulses appear in the data,
        the region is automatically counted as unstable.

        This method is described in "CRESST Collaboration, First results from the CRESST-III low-mass dark matter program"
        (10.1103/PhysRevD.100.102002).

        :param channel: The number of the channel on that we calculate the cut in the HDF5 file.
        :type channel: int
        :param significance: Pulse heights further than this factor times the pulse height standard deviation away from
            the mean pulse height are counted as unstable.
        :type significance: float
        :param max_gap: Intervals longer than this value (in minutes) without control pulses are automatically counted
            as unstable.
        :type max_gap: float
        :param lb: Pulse heights lower than this value are ignored.
        :type lb: float
        :param ub: Pulse heights higher than this value are ignored.
        :type ub: float
        :param instable_iv: A list of the instable intervals. If this is handed, the instable intervals are not calculated
            but those are used. Useful for e.g. the cut efficiency.
        :type instable_iv: list
        :param group: The group for which to calculate the controlpulse stability. Defaults to 'events'.
        :type group: str, optional
        """

        if self.exists("controlpulses"):
            cphs = self.get("controlpulses", "pulse_height", channel)
            hours_cp = self.get("controlpulses", "hours")
        else:
            cphs = None
            hours_cp = None

        hours_ev = self.get(group, "hours")

        try:
            flag_ev, flag_cp, instable_iv = controlpulse_stability(
                hours_ev=hours_ev, 
                cphs=cphs, 
                hours_cp=hours_cp,
                significance=significance, 
                max_gap=max_gap,
                lb=lb, 
                ub=ub, 
                instable_iv=instable_iv
            )
        except AssertionError:
            raise AttributeError('If you do not hand instable_iv, you need to have control pulses in the file!')

        self.set(
            "metainfo", 
            **{f"controlpulse_instable_ch{channel}": instable_iv},
            change_existing=True, 
            overwrite_existing=True,
        )
        self.set(
            group, 
            controlpulse_stability=flag_ev,
            dtype=bool,
            n_channels=self.nmbr_channels, 
            channel=channel, 
            change_existing=True,
            overwrite_existing=True,
        )

        if flag_cp is not None:
            self.set(
                "controlpulses",
                controlpulse_stability=flag_cp,
                dtype=bool,
                n_channels=self.nmbr_channels, 
                channel=channel, 
                change_existing=True,
                overwrite_existing=True,
            )

    def calc_testpulse_stability(self, channel: int, significance: float = 3, noise_level: float = 0.005,
                                 max_gap: float = 0.5, ub: float = None, lb: float = None):
        """
        Do a stability cut on the test pulses.

        The stability for the test pulses is similar to the stability cut for the control pulses, with the difference
        that we calculate average pulse height values for each individual test pulse amplitude value for the declaration
        of unstable testpulses. This cut is especially needed for the energy calibration, where single outlying test
        pulses can disturb the fit curve between TPA values and pulse heights.

        In the stability cut we assign a boolean value to each event, if it is within a stable region or not. Stable
        regions are defined as the interval between two stable test pulses. A test pulse is stable, if its height
        is within a certain number of standard deviations of the average test pulse height with its TPA.
        Single outlying test
        pulses are ignored. Test pulse heights higher than a certain maximal value or lower than a certain minimal
        value are also ignored. If for a duration of more than a certain interval no control pulses appear in the data,
        the region is automatically counted as unstable.

        :param channel: The number of the channel on that we calculate the cut in the HDF5 file.
        :type channel: int
        :param significance: Pulse heights further than this factor times the pulse height standard deviation away from
            the mean pulse height are counted as unstable.
        :type significance: float
        :param noise_level: Test pulses lower than this value are generally ignored, as they are probably triggered
            noise instead of actual pulses.
        :type noise_level: float
        :param max_gap: Intervals longer than this value (in minutes) without test pulses are automatically counted
            as unstable.
        :type max_gap: float
        :param lb: Pulse heights lower than this value are ignored.
        :type lb: float
        :param ub: Pulse heights higher than this value are ignored.
        :type ub: float
        """

        tpas = self.get('testpulses', 'testpulseamplitude')
        if len(tpas.shape) > 1:
            tpas = self.get('testpulses', 'testpulseamplitude', channel)
        tphs = self.get('testpulses', 'pulse_height', channel)
        hours_tp = self.get('testpulses', 'hours')
        hours_ev = self.get('events', 'hours')

        flag_ev, flag_tp = testpulse_stability(tpas, tphs, hours_tp, hours_ev,
                                               significance=significance, noise_level=noise_level, max_gap=max_gap,
                                               ub=ub, lb=lb)

        self.set(
                'events',
                testpulse_stability = flag_ev,
                dtype = bool,
                n_channels = self.nmbr_channels,
                channel = channel,
                overwrite_existing = True,
                )
        self.set(
                'testpulses',
                testpulse_stability = flag_tp,
                dtype = bool,
                n_channels=self.nmbr_channels,
                channel = channel,
                overwrite_existing = True,
                )

    def calc_calibration(self,
                         starts_saturation: list,  #
                         cpe_factor: list,
                         max_dist: float = 0.5,  # in hours
                         exclude_tpas: list = [],
                         plot: bool = False,
                         only_stable: bool = False,
                         cut_flag: list = None,
                         interpolation_method: str = 'linear',
                         poly_order: int = 5,
                         only_channels: list = None,
                         method: str = 'ph',
                         name_appendix_ev: str = '',
                         name_appendix_tp: str = '',
                         return_pulser_models: bool = False,
                         pulser_models: object = None,
                         name_appendix_energy: str = '',
                         rasterized: bool = True,
                         use_interpolation: bool = True,
                         kind:str=None,
                         **kwargs,
                         ):
        """
        Calculates the calibrated energies of all events with uncertainties.

        The energy calibration is a two step process.

        In the first step, we need an time continuous estimation of the pulse height for each injected TPA. This is
        either done with a spline fit, a linear regression or a gradient boosted regression tree. In the later two
        methods, an uncertainty estimation is included.

        In the second step, we fit for the time stamp of every event a higher order polyonmial to the TPA/pulse height
        relation, for which we value estimations at discrete TPA points. From this we can estimate a TPA value
        corresponding to the pulse height of the triggered event. The TPA is in a linear relation with the recoil energy,
        which is determined by the CPE factor. In the fitting process with a polynomial, we also include the uncertainties
        in the estimated pulse heights of the test pulses with an orthogonal distance relation, linear error propagation
        and the calculation of a prediction interval.

        Additional key word arguments get passed to the regressor model.

        This method was described in M. Stahlberg, Probing low-mass dark matter with CRESST-III : data analysis and first results,
        available via https://doi.org/10.34726/hss.2021.45935 (accessed on the 9.7.2021).

        :param starts_saturation: The pulse heights (V) at which the saturation of the pulses starts, for each channel.
        :type starts_saturation: list of floats
        :param cpe_factor: The CPE factors for all channels.
        :type cpe_factor: list of floats
        :param max_dist: If two testpulses are more than this interval (in hours) apart, a new spline or linear regression
            model is started for the consecutive region. If the regression tree is used for the time continuous pulse
            height estimation, this argument is not used.
        :type max_dist: float
        :param exclude_tpas: Testpulses with these TPA values are excluded from the energy calibration. This is useful,
            if there are only very few pulses with a certain TPA value.
        :type exclude_tpas: list of floats
        :param plot: If set, the continuous pulse height estimation and the TPA/PH polynomial fit are plotted.
        :type plot: bool
        :param only_stable: If set, only stable test pulses are included in the energy calibration.
        :type only_stable: bool
        :param cut_flag: If provided, this is list of bool values, that determines which test pulses are to be included
            in the energy calibration.
        :type cut_flag: list of bools
        :param interpolation_method: If 'linear', we take linear regressions for the continuous pulse height estimation
            and include an uncertainty estimation. If 'tree, we take a gradient boosted regression tree for the continuous pulse height estimation
            and include an uncertainty estimation.
        :type interpolation_method: str
        :param poly_order: The order of the polynomial that we fit to describe the TPA/PH relation. This should be
            between 3 and 5.
        :type poly_order: int
        :param only_channels: If set, the calibration is done only on the channels that are handed here.
        :type only_channels: list of ints or None
        :param method: Either 'ph' (main parameter pulse height), 'of' (optimum filter), 'sef' (standard event fit),
            'arrf' (array fit)
            or 'true_ph' (in case of simulated events - here you probably want to hand pulser models as well).
            Test pulse heights and event heights are then estimated with this method for the calibration.
        :type method: string
        :param name_appendix_ev: This is appended to the event pulse height estimation method, e.g. '_down16'.
        :type name_appendix_ev: string
        :param name_appendix_tp: This is appended to the test pulse height estimation method, e.g. '_down16'.
        :type name_appendix_tp: string
        :param name_appendix_energy: This is appended to the name of the created recoil energy data set.
        :type name_appendix_energy: string
        :param return_pulser_models: If set to true, a list of the used PulserModels is returned.
        :type return_pulser_models: bool
        :param pulser_models: Here a list of PulserModels that shall be used can be passed. This is useful in case the
            Calibration is done on one file with test pulses, but you want to predict the TPA equivalent values of another
            data set, e.g. the resolution data set, with the same pulser models.
        :type pulser_models: list of instances of PulserModel
        :param rasterized: The scatter plot gets rasterized (much faster).
        :type rasterized: bool
        :param use_interpolation: Use interpolation instead of polynomial fit for PH->TPA regression.
        :type use_interpolation: bool
        :param kind: The type of interpolation, gets handed to the scipy 1dinterpolate object.
        :type kind: str

        .. code-block:: python

            dh.calc_calibration(starts_saturation=[1.5, 0.8],
                                cpe_factor=[1, 1],
                                exclude_tpas=[0.01],
                                plot=True,
                                method='tree',
                                poly_order=3,
                                )

        .. code-block:: text

            Energy Calibration for Channel  0
            Unique TPAs:  [ 0.02        0.1         0.2         0.40000001  0.60000002  0.80000001
            1.          2.          3.          4.          5.          6.
            7.          8.          9.         10.        ]
            Plot Regression Polynomial at 20.8 hours.
            Calculating Recoil Energies: 0.0 %
            Calculating Recoil Energies: 65.3 %
            Energy Calibration for Channel  1
            Unique TPAs:  [ 0.02        0.1         0.2         0.40000001  0.60000002  0.80000001
            1.          2.          3.          4.          5.          6.
            7.          8.          9.         10.        ]
            Plot Regression Polynomial at 20.8 hours.
            Calculating Recoil Energies: 0.0 %
            Calculating Recoil Energies: 65.3 %
            Finished.

        .. image:: ../pics/Ch0_tphs.png

        .. image:: ../pics/Ch0_cal.png

        .. image:: ../pics/Ch1_tphs.png

        .. image:: ../pics/Ch1_cal.png
        """

        with h5py.File(self.path_h5, 'r+') as f:

            if cpe_factor is None:
                cpe_factor = [None for i in range(self.nmbr_channels)]

            if method == 'ph':
                evhs = np.array(f['events']['mainpar' + name_appendix_ev][:, :, 0])
                if pulser_models is None:
                    tphs = np.array(f['testpulses']['mainpar' + name_appendix_tp][:, :, 0])
            elif method == 'of':
                evhs = np.array(f['events']['of_ph' + name_appendix_ev])
                if pulser_models is None:
                    tphs = np.array(f['testpulses']['of_ph' + name_appendix_tp])
            elif method == 'sef':
                evhs = np.array(f['events']['sev_fit_par' + name_appendix_ev][:, :, 0])
                if pulser_models is None:
                    tphs = np.array(f['testpulses']['sev_fit_par' + name_appendix_tp][:, :, 0])
            elif method == 'arrf':
                evhs = np.array(f['events']['arr_fit_par' + name_appendix_ev][:, :, 0])
                if pulser_models is None:
                    tphs = np.array(f['testpulses']['arr_fit_par' + name_appendix_tp][:, :, 0])
            elif method == 'true_ph':
                evhs = np.array(f['events']['true_ph'])
                if pulser_models is None:
                    if 'true_ph' in f['testpulses']:
                        tphs = np.array(f['testpulses']['true_ph'])
                    else:
                        tphs = np.array(f['testpulses']['mainpar' + name_appendix_tp][:, :, 0])
            else:
                raise KeyError('Pulse Height Estimation method not implemented, try ph, of, sef or true_ph.')

            ev_hours = np.array(f['events']['hours'])
            if pulser_models is None:
                tpas = np.array(f['testpulses']['testpulseamplitude'])
                if len(tpas.shape) == 1:
                    tpas = np.tile(tpas, (self.nmbr_channels, 1))
                tp_hours = np.array(f['testpulses']['hours'])

                if only_stable:
                    stable = np.array(f['testpulses']['testpulse_stability'], dtype=bool)
                else:
                    stable = np.ones(tpas.shape, dtype=bool)
                if cut_flag is not None:
                    stable = np.logical_and(stable, cut_flag)

            f['events'].require_dataset(name='recoil_energy' + name_appendix_energy,
                                        shape=(self.nmbr_channels, len(ev_hours)),
                                        dtype=float)
            f['events'].require_dataset(name='tpa_equivalent' + name_appendix_energy,
                                        shape=(self.nmbr_channels, len(ev_hours)),
                                        dtype=float)
            f['events'].require_dataset(name='recoil_energy_sigma' + name_appendix_energy,
                                        shape=(self.nmbr_channels, len(ev_hours)),
                                        dtype=float)
            f['events'].require_dataset(name='tpa_equivalent_sigma' + name_appendix_energy,
                                        shape=(self.nmbr_channels, len(ev_hours)),
                                        dtype=float)

            if only_channels is None:
                only_channels = list(range(self.nmbr_channels))

            if pulser_models is None:
                pulser_models = [None for i in range(self.nmbr_channels)]

            for channel in only_channels:
                print('Energy Calibration for Channel ', channel)

                if pulser_models[channel] is None:
                    pulser_models[channel] = PulserModel(start_saturation=starts_saturation[channel],
                                                         max_dist=max_dist,
                                                         **kwargs)

                    pulser_models[channel].fit(tphs=tphs[channel, stable[channel]],
                                               tpas=tpas[channel, stable[channel]],
                                               tp_hours=tp_hours[stable[channel]],
                                               exclude_tpas=exclude_tpas,
                                               interpolation_method=interpolation_method,
                                               )

                if plot:
                    pulser_models[channel].plot(poly_order=poly_order,
                                                rasterized=rasterized,
                                                use_interpolation=use_interpolation,
                                                kind=kind,
                                                )

                f['events']['recoil_energy' + name_appendix_energy][channel, ...], \
                f['events']['recoil_energy_sigma' + name_appendix_energy][channel, ...], \
                f['events']['tpa_equivalent' + name_appendix_energy][channel, ...], \
                f['events']['tpa_equivalent_sigma' + name_appendix_energy][channel, ...] = pulser_models[
                    channel].predict(evhs=evhs[channel],
                                     ev_hours=ev_hours,
                                     poly_order=poly_order,
                                     cpe_factor=cpe_factor[channel],
                                     use_interpolation=use_interpolation,
                                     kind=kind,
                                     )
        print('Finished.')
        if return_pulser_models:
            return pulser_models

    def calc_light_correction(self,
                              scintillation_efficiency: float,
                              channels_to_calibrate: list = [0],
                              light_channel: int = 1):
        """
        Calculate the correction of the energy estimation that comes from the scintillation of light.

        When a recoil happens inside an absorber crystal, both a phonon and a light signal emerge, the recoil energy is
        therefore split apart. If we only uns the phonon channel to estimate the recoil enery, we have an error depending
        on the share of energy that went into scintillation light. It is therefor necessary to correct the energy of the
        phonon channel with a light-energy-dependent factor.

        This method was described in "F. Reindl (2016), Exploring Light Dark Matter With CRESST-II Low-Threshold Detectors",
        available via http://mediatum.ub.tum.de/?id=1294132 (accessed on the 9.7.2021).

        :param scintillation_efficiency: The share of the recoil energy that is turned into scintillation light.
        :type scintillation_efficiency: float >0, <1
        :param channels_to_calibrate: All channels that scintillate light and are used as energy estimators (typically the phonon channel).
        :type channels_to_calibrate: list
        :param light_channel: The number of the channel that is the light channel, typically 1, but e.g. 2 for Gode modules.
        :type light_channel: int
        """

        with h5py.File(self.path_h5, 'r+') as f:
            recoil_energy = np.array(f['events']['recoil_energy'])

            f['events'].require_dataset(name='corrected_energy',
                                        shape=(len(channels_to_calibrate), len(recoil_energy[0])),
                                        dtype=float)

            for channel in channels_to_calibrate:
                f['events']['corrected_energy'][channel, ...] = light_yield_correction(
                    phonon_energy=recoil_energy[channel],
                    light_energy=recoil_energy[light_channel],
                    scintillation_efficiency=scintillation_efficiency)

    def exposure(self,
                 detector_mass=None,  # in kg
                 max_dist=0.1,  # in hours
                 tp_exclusion_interval=1,  # in seconds
                 return_values=False,
                 exclude_instable=True,
                 ):
        """
        Calculate the exposure in the data set.

        This method calculated the live time of the detector by excluding all test pulses, instable intervals and
        non-measurement times. If a detector mass is handed, the exposure is calculated as well. For each event, if any
        of the control pulses from all channels is unstable, or if the rate cut excluded it, the event is excluded.

        :param detector_mass: The mass of the detector in kg.
        :type detector_mass: float
        :param max_dist: The maximal distance between two test pulses in hours, such that the interval in between is still counted
            as measurement time.
        :type max_dist: float
        :param tp_exclusion_interval: The time in seconds that has to be excluded for every test pulse. Typically this
            is 1.5`*`length of record window, i.e. ~ a second for a window of length 16384 samples and 25 kHz sample frequency.
        :type tp_exclusion_interval: float
        :param return_values: If this is set to True, a tuple of (exposure, live_time) is returned.
        :type return_values: bool
        :param exclude_instable: If True, all intervals in between unstable control pulses or which are excluded by
            the rate cut, are counted as dead time.
        :type exclude_instable: bool
        """

        with h5py.File(self.path_h5, 'r+') as f:

            hours_tp = f['testpulses']['hours']
            hours_cp = f['controlpulses']['hours']
            rate_cp = f['controlpulses']['rate_cut']
            stability_cp = f['controlpulses']['controlpulse_stability']

            good_intervals = []
            dead_time = 0
            buffer_cond = False

            print('\n Calc Live Time.')
            # calc live time from stability and rate flags
            for i in tqdm(range(1, len(hours_cp))):
                if hours_cp[i] - hours_cp[i - 1] < max_dist:  # check if gap too large (e.g. file break)

                    if exclude_instable:
                        # check if this cp is ok
                        cond = rate_cp[i]
                        for c in range(self.nmbr_channels):
                            cond = np.logical_and(cond, stability_cp[c, i])

                        # put time to good time
                        if cond:
                            good_intervals.append((hours_cp[i - 1], hours_cp[i]))
                            dead_time += tp_exclusion_interval / 3600
                            # ignore if only single cp was not ok
                            if buffer_cond:
                                good_intervals.append((hours_cp[i - 2], hours_cp[i - 1]))
                                dead_time += tp_exclusion_interval / 3600
                                buffer_cond = False
                        elif not buffer_cond:
                            buffer_cond = True  # if next cp is ok, this interval is also good
                        else:
                            buffer_cond = False
                    else:
                        good_intervals.append((hours_cp[i - 1], hours_cp[i]))
                        dead_time += tp_exclusion_interval / 3600
                else:
                    buffer_cond = False

            print('\n Exclude Test Pulses.')
            # exclude the record windows of testpulses
            tp_flag = np.zeros(len(hours_tp), dtype=bool)
            for (l, u) in tqdm(good_intervals):
                tp_flag[np.logical_and(hours_tp > l, hours_tp < u)] = True

            dead_time += np.sum(tp_flag) * tp_exclusion_interval / 3600

            good_hours = np.sum([u - l for (l, u) in good_intervals]) - dead_time

        print('Good Measurement Time: {:.3f}/{:.3f} hours, {:.3f}%.'.format(good_hours,
                                                                            good_intervals[-1][1],
                                                                            100 * good_hours / good_intervals[-1][1]))
        print('Dead Time: {:.3f} hours'.format(dead_time))
        if detector_mass is not None:
            exposure = good_hours / 24 * detector_mass
            print('Exposure: {:.6f} kg * days.'.format(exposure))

        if return_values and detector_mass is not None:
            return (exposure, good_hours)
        elif return_values:
            return (None, good_hours)
