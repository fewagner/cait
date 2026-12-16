from typing import List, Tuple, Union

from functools import partial
import numba
import numpy as np

import cait.versatile as vai

from ..functionbase import ScalarFncBaseclass
from ..processing.optimumfiltering import OptimumFiltering, OptimumFiltering2D
from ..processing.removebaseline import RemoveBaseline

@numba.guvectorize(
    [(
        # Inputs ---------------------------
        numba.float64[:, :], # event
        numba.int32[:, :],   # where
        numba.int32[:],      # relative_to
        # Outputs --------------------------
        numba.int32[:],      # out_max_inds
        numba.int32[:],      # out_eval_inds
        numba.float64[:],    # out_max_vals
        numba.float64[:],    # out_vals
        numba.int32[:, :],   # where_actual
    )], 
    '(n,m),(n,k),(n)->(n),(n),(n),(n),(n,k)',
    nopython=True,
)
def _max_search(
    # Inputs ----
    event,
    where, 
    relative_to, 
    # Outputs ---
    out_max_inds, 
    out_eval_inds, 
    out_max_vals, 
    out_vals, 
    where_actual,
):
    """
    Perform the evaluation/maximum search on the filtered traces. If applicable, it is done considering relative search/evaluation intervals between channels.

    Note that this is a ``numba`` pre-compiled function which automatically dispatches additional dimensions. Also note that the function signature includes the outputs as well (as this is the mechanism required by ``numpy``/``numba``).

    :param event: The event. Has to have shape (N, M), where N is the number of channels (needs to be 1 if single-channel) and M is the number of samples. Can also have shape (L, N, M) in which case it is treated as a batch of L (multi-channel) events. The outputs will then be of shape (L, ...) as well.
    :type event: np.ndarray
    :param where: Integer array specifying where to search for the maxima (one entry per channel). Has shape (N, 2), where, again, N is the number of channels. The first column then corresponds to the search interval starts, and the second one to the search interval ends. If they are identical, the trace is just evaluated at the specified sample.
    :type where: np.ndarray
    :param relative_to: Integer array specifying relative to which channel the ``where`` argument applies. If -1, it applies globally, e.g. if the corresponding entry in ``where`` says [100, 200], the maximum in the sample interval [100, 200] is searched. If it is anything BUT -1, the interval has to be understood relative to the (previously found) maximum of the respective channel. E.g. if 0 and the maximum of channel 0 is at sample 137, a ``where`` entry of [100, 200] would cause a search in the interval [237, 337].
    :type relative_to: np.ndarray

    :return: Tuple of the arrays' maximum indices (regardless of whether they were evaluated at those indices), the arrays' evaluation indices, the values of the arrays at the maximum indices, the values of the arrays at the evaluation indices, and the index interval that was actually searched (in global index coordinates).
    :rtype: Tuple[np.ndarray]
    """
    # Initialize all output arrays with zeros.
    for j in range(event.shape[-2]):
        if event.ndim > 2:
            for k in range(event.shape[-3]):
                out_max_inds[k, j] = 0
                out_eval_inds[k, j] = 0
                out_max_vals[k, j] = 0.0
                out_vals[k, j] = 0.0
                where_actual[k, j, :] = np.zeros(where.shape[-1])
        else:
            out_max_inds[j] = 0
            out_eval_inds[j] = 0
            out_max_vals[j] = 0.0
            out_vals[j] = 0.0
            where_actual[j, :] = np.zeros(where.shape[-1])
                
    n_ch = event.shape[-2]

    # Array to keep track of which channels were already evaluated.
    done = np.zeros((n_ch, 1), dtype=numba.boolean)

    # Find global triggers first (those which are not relative to
    # any other channel, i.e. have relative_to=-1)
    for i in range(n_ch):
        if relative_to[i] < 0:
            # Evaluation at fixed index.
            if where[i, 0] == where[i, 1]:
                out_eval_inds[i] = where[i, 0]
            # Max search in defined interval.
            else:
                a, b = where[i]
                out_eval_inds[i] = np.argmax(event[i][a:b]) + a
           
            done[i] = True
        
        # Save the actual evaluation interval.
        where_actual[i, 0] = where[i, 0]
        where_actual[i, 1] = where[i, 1]
        
    # The calling function made sure that all other entries in 'relative_to'
    # specify one of the already calculated channels, so we can loop until
    # we disentangled the dependencies.
    # We cannot go through the list once from the beginning because if we 
    # do so, references to channels later in the list are impossible.
    while not np.all(done):
        for i in range(n_ch):
            if done[i]:
                continue

            # If the channel that channel i references has already been marked
            # as ready, we can calculate the pulse height for channel i as well.
            if done[relative_to[i]]:
                # Evaluation at fixed index
                if where[i, 0] == where[i, 1]:
                    out_eval_inds[i] = where[i, 0] + out_eval_inds[relative_to[i]]
                # Max search in defined interval relative to specified channel.
                else:
                    a, b = where[i]
                    a = out_eval_inds[relative_to[i]] + a
                    b = out_eval_inds[relative_to[i]] + b
                    out_eval_inds[i] = np.argmax(event[i][a:b]) + a

                # Save the actual evaluation interval.
                where_actual[i, 0] = where[i, 0] + out_eval_inds[relative_to[i]]
                where_actual[i, 1] = where[i, 1] + out_eval_inds[relative_to[i]]
                # Now channel i is ready as well.
                done[i] = True
    
    # Use the evaluation indices that we constructed above to just evaluate
    # the arrays. Also calculate the array maxima (positions).
    for i in range(n_ch):
        out_max_inds[i] = np.argmax(event[i])
        out_vals[i] = event[i][out_eval_inds[i]]
        out_max_vals[i] = event[i][out_max_inds[i]]

    # Note that the function doesn't return here but through its input arguments.
    # See https://numba.pydata.org/numba-doc/dev/user/vectorize.html#the-guvectorize-decorator


@numba.guvectorize(
    [(
        # Inputs ---------------------------
        numba.float64[:, :], # event
        numba.int32[:],      # eval_pos
        numba.float64[:, :], # sev
        numba.float64[:],    # phs
        numba.int32[:],      # sev_eval_pos
        numba.int32,         # peak_rms_width
        # Outputs --------------------------
        numba.float64[:],    # rms
        numba.float64[:],    # rms_peak
    )], 
    '(n,m),(n),(n,m),(n),(n),()->(n),(n)',
    nopython=True,
) 
def _rms(event, eval_pos, sev, phs, sev_eval_pos, peak_rms_width, rms, rms_peak):
    """
    Calculate the filter (peak) RMS between filtered events and a scaled reference SEV at a given position.

    Note that this is a ``numba`` pre-compiled function which automatically dispatches additional dimensions. Also note that the function signature includes the outputs as well (as this is the mechanism required by ``numpy``/``numba``).

    :param event: The filtered event. Has to have shape (N, M), where N is the number of channels (needs to be 1 if single-channel) and M is the number of samples. Can also have shape (L, N, M) in which case it is treated as a batch of L (multi-channel) events. The outputs will then be of shape (L, ...) as well.
    :type event: np.ndarray
    :param eval_pos: The evaluation positions obtained in '_max_search'. Has to have shape (L, N).
    :type eval_pos: np.ndarray
    :param sev: The filtered SEV to compare to. It is scaled by 'phs' and shifted to align with 'eval_pos'. Has to have shape (N, M)
    :type sev: np.ndarray
    :param phs: The pulse heights obtained in '_max_search', used to scale 'sev'. Has to have shape (L, N, M).
    :type phs: np.ndarray
    :param sev_eval_pos: The evaluation positions of the SEV (positions where the SEV would get evaluated according to the maximum search requirements of '_max_search'). It is used to align it with 'eval_pos'. Has to have shape (N,).
    :type sev_eval_pos: np.ndarray
    :param peak_rms_width: The number of samples (before and after 'eval_pos') that are used for calculating the peak RMS. Has to be a scalar.
    :type peak_rms_width: np.ndarray

    :return: Tuple of RMS and peak RMS values for all events.
    :rtype: Tuple[np.ndarray]
    """
    # Initialize all output arrays.
    for j in range(event.shape[-2]):
        if event.ndim > 2:
            for k in range(event.shape[-3]):
                rms[k, j] = 0.0
                rms_peak[k, j] = 0.0
        else:
            rms[j] = 0.0
            rms_peak[j] = 0.0

    n_ch = event.shape[-2]
    
    for i in range(n_ch):
        shift = eval_pos[i] - sev_eval_pos[i]
        
        lpb = eval_pos[i] - peak_rms_width
        upb = eval_pos[i] + peak_rms_width + 1
        
        # These indices are a nightmare. Do not touch unless you have good
        # reason to. They were validated to be correct (by filtering a SEV
        # and requiring that the RMS and fit RMS are ~0).
        if shift == 0:
            reference = phs[i]*sev[i]
            cropped_event = event[i]
            reference_peak = reference[lpb:upb]
            cropped_event_peak = event[i][lpb:upb]
        elif shift > 0:
            # 'Move' reference to the right.
            reference = phs[i]*sev[i][:-shift]
            # Crop event according to reference's shift.
            cropped_event = event[i][shift:]
            reference_peak = reference[lpb-shift:upb-shift]
            cropped_event_peak = event[i][lpb:upb]
        else:
            # 'Move' reference to the left (note that 'shift' here is negative).
            reference = phs[i]*sev[i][-shift:]
            # Crop event according to reference's shift.
            cropped_event = event[i][:shift]
            reference_peak = reference[lpb:upb]
            cropped_event_peak = event[i][lpb:upb]
        
        # Only calculate RMS if the same number of samples survive (and any at all).
        samples_left_ev = cropped_event.size
        samples_left_ref = reference.size
        if samples_left_ev == samples_left_ref and samples_left_ref > 0:
            rms[i] = np.sqrt(np.mean((reference - cropped_event)**2))
        
        # Only calculate peak RMS if the same number of samples survive (and any at all).
        peak_samples_left_ev = cropped_event_peak.size
        peak_samples_left_ref = reference_peak.size
        if peak_samples_left_ev == peak_samples_left_ref and peak_samples_left_ref > 0:
            rms_peak[i] = np.sqrt(np.mean((reference_peak - cropped_event_peak)**2))


def _mixed_of_helper(event, of_list, filter_groups):
    # Helper function that resolves a mix of 1D and 2D OFs.
    # Feel free to come up with something more elegant. This is terrible.
    all_evaluations = []
    for of, fg in zip(of_list, filter_groups):
        if isinstance(fg, int):
            all_evaluations.append(of(event[..., [fg,], :]))
        else:
            all_evaluations.append(of(event[..., list(fg), :]))

    n_channels_effective = len(of_list)
    n_out_samples = all_evaluations[-1].shape[-1]

    if event.ndim == 3:
        if n_channels_effective > 1:
            out = np.zeros((event.shape[0], n_channels_effective, n_out_samples))
            for i, res in enumerate(all_evaluations):
                out[:, i, :] = res.squeeze()
        else:
            out = np.zeros((event.shape[0], 1, n_out_samples))
            out[:, 0, :] = all_evaluations[0].squeeze()
    # Has to have ndim=2. In that case, it cannot be batched anymore.
    elif n_channels_effective > 1:
        out = np.zeros((n_channels_effective, n_out_samples))
        for i, res in enumerate(all_evaluations):
            out[i, :] = res.squeeze()
    # Has to have ndim=2, no batches, and only one output trace.
    else:
        out = np.zeros((1, n_out_samples))
        out[0, :] = all_evaluations[0].squeeze()

    return out

def _inverse(noise_model, norm):
    """
    Calculate the inverse of the NPS/NCM for every filter group, and apply a normalization.
 
    Noise covariance matrices are converted to the same shape ``(F, R, R)``, where ``F=M//2+1`` is the number of frequency bins, M the record window length and R the size of the group.

    :param noise_model: The noise model (in V²/Hz) of the filter group. Either a noise power spectrum (NPS) of shape ``(F,)`` for a one-channel group, or a noise covariance matrix (NCM) of shape ``(R, R, F)`` for a R-channel group. 
    :type noise_model: np.ndarray
    :param norm: Factor to convert the NPS (in V²/Hz) into the squared Fourier coefficients of the noise. It is ``M/(2*dt)``, where ``dt`` is the time between two consecutive samples in seconds.
    :type norm: float
 
    :return: The inverted NPS/NCM. Has shape ``(F, R, R)``.
    :rtype: np.ndarray
    """
    noise_model = np.asarray(noise_model)
    if noise_model.ndim == 1:                        # NPS: (n_freqs) -> (1, 1, n_freqs)
        noise_model = noise_model.real[None, None]
    noise_model = np.moveaxis(noise_model, -1, 0)    # NCM: (n_ch, n_ch, n_freqs) -> (n_freqs, n_ch, n_ch)
    inverse_cov = np.zeros(noise_model.shape, dtype=np.complex128)
    
    # The 0-th bin is not inverted (its noise power is zero after baseline removal) and stays 0, so it does not contribute to chi2.
    inverse_cov[1:] = np.linalg.inv(noise_model[1:] * norm)
    return inverse_cov
 
def _pad_stack(matrices):
    """
    Stack per-group matrices of shape (F, R, R) into (n_groups, F, S, S), zero-padded to S = maximum group size.
    """
    max_size = max(inv.shape[-1] for inv in matrices)
    out = np.zeros((len(matrices), matrices[0].shape[0], max_size, max_size), dtype=np.complex128)
    for k, inv in enumerate(matrices):
        size = inv.shape[-1]
        out[k, :, :size, :size] = inv
    return out

def _pad_channels(groups):
    """
    Pad each group's channel list to the largest group size, shape (n_groups, max_size).

    Padded slots repeat the group's first channel (any valid index works,
    since the matching rows/columns of the inverse covariance are zero).

    e.g. for groups = [(0, 1), 2], _pad_channels(groups) returns [(0, 1), (2, 2)]
    """
    max_size = max(len(g) for g in groups)
    out = np.empty((len(groups), max_size), dtype=np.int64)
    for k, channels in enumerate(groups):
        out[k, :len(channels)] = channels
        out[k, len(channels):] = channels[0]
    return out

@numba.guvectorize(
    [(
        # Inputs ---------------------------
        numba.float64[:, :],           # event (n_channels, n_event_samples)
        numba.float64[:, :],           # sev   (n_channels, n_samples)
        numba.float64[:],              # pulse_heights (n_groups,)
        numba.int64[:],                # eval_pos (n_groups,), event evaluation position
        numba.int64[:],                # sev_eval_pos (n_groups,), SEV evaluation position
        numba.int64[:, :],             # channels (n_groups, max_g_size); 1-ch group = (c, c, ...)
        # Outputs --------------------------
        numba.float64[:, :],           # residual (n_channels, n_samples)
    )],
    "(c,e),(c,n),(g),(g),(g),(g,r)->(c,n)",
    nopython=True, cache=True,
)
def _time_domain_residual(event, sev, pulse_heights, eval_pos, sev_eval_pos, grouped_channels, residual):
    """
    Calculate the residual between the events and the scaled standard event (SEV) in the time domain, i.e. ``residual = event_window - pulse_height * sev``, where ``event_window`` is the part of the event whose pulse is aligned with the pulse of the SEV.
 
    The alignment uses ``shift = eval_pos - sev_eval_pos``. If the event has as many samples as the SEV (``method='circular'``), the SEV is shifted by ``shift`` samples, circularly. If the event is longer (``method='linear'``, at least 3M samples), the event is cropped to M samples instead, starting at sample ``M + shift``. If this window is not inside the event, the residual is NaN.
 
    Note that this is a ``numba`` pre-compiled function which automatically dispatches additional dimensions (and that the outputs are part of the signature).
 
    :param event: The event. Has to have shape (N, E), where N is the number of channels and E is the number of samples of the event, which can be equal (if ``method='circular'``) or larger (if ``method='linear'``) than M. Can also have shape (L, N, E) for a batch of L events.
    :type event: np.ndarray
    :param sev: The standard event. Has to have shape (N, M).
    :type sev: np.ndarray
    :param pulse_heights: The pulse height of each filter group, shape (G,) or (L, G).
    :type pulse_heights: np.ndarray
    :param eval_pos: The evaluation position of the event for each filter group, shape (G,) or (L, G).
    :type eval_pos: np.ndarray
    :param sev_eval_pos: The evaluation position of the SEV for each filter group, shape (G,).
    :type sev_eval_pos: np.ndarray
    :param grouped_channels: The channels of each filter group, shape (G, S). A one-channel group lists its channel S times, where S is the maximum group size.
    :type grouped_channels: np.ndarray
 
    :return: The residual. Has shape (N, M), or (L, N, M) for a batch of events.
    :rtype: np.ndarray
    """
    n_samples = sev.shape[-1]

    # For an event with more samples than the SEV (method='linear'), the filtered trace starts at sample M of
    # the event (see 'OptimumFiltering'), i.e. the record window starts after M extra samples.
    extra_samples = event.shape[-1] - n_samples
    for group in range(pulse_heights.shape[0]):
        shift = eval_pos[group] - sev_eval_pos[group]
        for slot in range(grouped_channels.shape[-1]):
            channel = grouped_channels[group, slot]
            if slot > 0 and channel == grouped_channels[group, 0]:
                continue    # padded slot, skip evaluation
            if extra_samples == 0:
                # Shift the event circularly: shifted_event[i] = shifted_event[(i + shift)]
                event_index = shift
                for i in range(n_samples):
                    residual[channel, i] = (event[channel, event_index]
                                            - pulse_heights[group] * sev[channel, i])
                    event_index += 1
                    if event_index == n_samples:
                        event_index = 0
            else:
                # Crop the event, such that its pulse is aligned with the SEV
                start = n_samples + shift
                if start < 0 or start + n_samples > event.shape[-1]:
                    for i in range(n_samples):
                        residual[channel, i] = np.nan   # window is not inside the event
                else:
                    for i in range(n_samples):
                        residual[channel, i] = (event[channel, start + i]
                                                - pulse_heights[group] * sev[channel, i])
 
 
 
@numba.guvectorize(
    [(
        # Inputs ---------------------------
        numba.complex128[:, :],        # residual_fft (n_channels, n_freqs)
        numba.int64[:, :],             # grouped_channels (n_groups, max_g_size); 1-ch group = (c, c, ...)
        numba.complex128[:, :, :, :],  # weighted_inverse_cov (n_groups, n_freqs, max_g_size, max_g_size)
        # Outputs --------------------------
        numba.float64[:],              # chi2 (n_groups,)
    )],
    "(n,f),(g,s),(g,f,s,s)->(g)",
    nopython=True, cache=True,
)
def _residual_of_chi2(residual_fft, grouped_channels, weighted_inverse_cov, chi2):
    """
    Calculate the chi2 of every filter group from the Fourier transform of the residual.
 
    For every frequency, the residual squared is weighted with the inverse NPS/NCM, and the results are summed over all frequencies: ``chi2 = sum_f residual^H W residual``, where ``W`` is the weighted inverse noise matrix. Since ``W`` is Hermitian, this can be written as: ``W_ii |res_i|^2 + 2 Re(conj(r_i) W_ij r_j)``.
 
    Note that this is a ``numba`` pre-compiled function which automatically dispatches additional dimensions. Also note that the function signature includes the outputs as well (as this is the mechanism required by ``numpy``/``numba``).
 
    :param residual_fft: The Fourier transform (``np.fft.rfft``) of the residual. Has to have shape (N, F), where N is the number of channels and F is the number of frequency bins. Can also have shape (L, N, F) in which case it is treated as a batch of L (multi-channel) events. The output will then be of shape (L, G) as well.
    :type residual_fft: np.ndarray
    :param grouped_channels: Integer array that specifies which channels belong to which filter group. Has shape (G, S), where G is the number of filter groups, and S is the maximum size of a group. For a S-channel group, it contains all the channels. For a one-channel group, it contains the same channel S times.
    :type grouped_channels: np.ndarray
    :param weighted_inverse_cov: The inverse noise covariance matrices, multiplied with the weight of each frequency bin (see '_make_residual_chi2'). Has to have shape (G, F, S, S). For one-channel groups, only the entry [0, 0] of each matrix is used.
    :type weighted_inverse_cov: np.ndarray
 
    :return: The chi2 value of each filter group. Has shape (G,), or (L, G) for a batch of events.
    :rtype: np.ndarray
    """
    n_members = grouped_channels.shape[-1]
    for group in range(grouped_channels.shape[-2]):
        total = 0.0
        for freq in range(residual_fft.shape[-1]):
            for i in range(n_members):
                res_i = residual_fft[grouped_channels[group, i], freq]
                # Diagonal term: W_ii |r_i|^2 (W_ii is real for Hermitian W)
                total += (
                    weighted_inverse_cov[group, freq, i, i].real
                    * (res_i.real**2 + res_i.imag**2)
                )
                # Off-diagonal: W is Hermitian, so (i,j) and (j,i) combine into 2 Re(conj(r_i) W_ij r_j)
                for j in range(i + 1, n_members):
                    res_j = residual_fft[grouped_channels[group, j], freq]
                    total += 2.0 * (
                        res_i.conjugate() * weighted_inverse_cov[group, freq, i, j] * res_j
                    ).real
        chi2[group] = total
 
 
def _chi2(event, pulse_heights, eval_pos, *, sev, sev_eval_pos, grouped_channels,
          weighted_inverse_cov, dof):
    """
    Calculate the chi2 and the reduced chi2 of the fit of the SEV to the event, for every filter group.
 
    The SEV is scaled with the pulse height, shifted to the position of the event pulse and subtracted from the event (in the time domain) to get the event residuals.
    The chi-squared of the residual is calculated with the NPS/NCM. The reduced chi-squared is the chi2 divided by the degrees of freedom.
 
    :param event: The event in the time domain. Has to have shape (N, E), where N is the number of channels and E is the number of samples, that can be equal to or larger than M (the number of samples of the SEV) (see '_time_domain_residual'). Can also have shape (L, N, E) in which case it is treated as a batch of L (multi-channel) events. The outputs will then be of shape (L, ...) as well.
    :type event: np.ndarray
    :param pulse_heights: The pulse heights (obtained in '_max_search'), one for each filter group. Has to have shape (G,), where G is the number of filter groups. For a batch of events it has shape (L, G).
    :type pulse_heights: np.ndarray
    :param eval_pos: The evaluation positions of the event (obtained in '_max_search'), one for each filter group. Has shape (G,), or (L, G) for a batch of events.
    :type eval_pos: np.ndarray
    :param sev: The standard event. Has to have shape (N, M).
    :type sev: np.ndarray
    :param sev_eval_pos: The evaluation positions of the SEV, one for each filter group. Has to have shape (G,).
    :type sev_eval_pos: np.ndarray
    :param grouped_channels: Integer array that specifies which channels belong to which filter group. Has shape (G, S). For a one-channel group, it contains the same channel S times.
    :type grouped_channels: np.ndarray
    :param weighted_inverse_cov: The inverse NPSs/NCMs, multiplied with the weight of each frequency bin. Has shape (G, F, S, S), where F = M//2+1.
    :type weighted_inverse_cov: np.ndarray
    :param dof: The degrees of freedom of each filter group. Has shape (G,).
    :type dof: np.ndarray
 
    :return: Tuple of the chi2 and the reduced chi2 of all filter groups. Both have shape (N), or (N, G) for a batch of events.
    :rtype: Tuple[np.ndarray]
    """
    residual = _time_domain_residual(
        np.asarray(event, dtype=np.float64),
        sev,
        np.asarray(pulse_heights, dtype=np.float64),
        np.asarray(eval_pos, dtype=np.int64),
        sev_eval_pos,
        grouped_channels,
    )
    chi2 = _residual_of_chi2(
        np.fft.rfft(residual, axis=-1), grouped_channels, weighted_inverse_cov
    )
    return chi2, chi2 / dof
 
 
def _make_residual_chi2(sev, sev_eval_pos, noise_models, filter_groups,
                       fit_time_per_group):
    """
    Prepares and returns a function that calculates the chi2 of events, by setting everything that does not depend on the single event.
 
    :param sev: The standard events. Has to have shape (N, M), where N is the number of channels and M is the number of samples. The events that are passed to the returned function need the same number of samples (i.e. ``method='linear'`` is not supported).
    :type sev: np.ndarray
    :param sev_eval_pos: The evaluation positions of the filtered SEV, one for each filter group. Has to have shape (G,), where G is the number of filter groups.
    :type sev_eval_pos: np.ndarray
    :param noise_models: The noise models in V²/Hz. Has to be a list with one entry for each filter group: a noise power spectrum (NPS) of shape (M//2+1,) for a one-channel group, or a noise covariance matrix (NCM) of shape (R, R, M//2+1) for a R-channel group.
    :type noise_models: List[np.ndarray]
    :param filter_groups: The filter groups, i.e. a list of integers (one-channel groups) and tuples of integers (multi-channel groups). See :class:`OFPulseHeight`.
    :type filter_groups: List[Union[int, Tuple[int]]]
    :param fit_time_per_group: Integer array with one entry for each filter group. It is 1 if the pulse position of the group was found with a maximum search, and 0 if the filtered trace was evaluated at a fixed sample. Has to have shape (G,).
    :type fit_time_per_group: np.ndarray
 
    :return: A function ``f(event, pulse_heights, eval_pos)`` that returns the tuple (chi2, reduced chi2) of all filter groups. See '_chi2' for the arguments.
    :rtype: Callable
    """
    sev = np.atleast_2d(sev).astype(np.float64)
    n_samples = sev.shape[-1]

    dt_us = noise_models[0].dt_us
 
    # Compute NPS normalization
    norm = n_samples / (2 * dt_us * 1e-6)

    # Convert filter_groups to a list of tuples
    groups = [
        (group,)
        if isinstance(group, (int))
        else tuple(group)
        for group in filter_groups
    ]
    # Invert the noise covariance matrices
    inverses = [_inverse(nm, norm) for nm in noise_models]

    # Check that the NCM and channel groups have matching dimensions
    for k, (inv, group) in enumerate(zip(inverses, groups)):
        if inv.shape[-1] != len(group):
            raise ValueError(
                f"Filter group {k} has {len(group)} channel(s), but its noise model "
                f"has size {inv.shape[-1]}"
            )
 
    #Pad and stack the inverse NCMs to have shape (n_groups, n_freqs, max_g_size, max_g_size)
    inverse_cov = _pad_stack(inverses)
    # Pad channels so that each tuple has the same length
    grouped_channels = _pad_channels(groups)

    #Weigh the COV matrices: each complex bin has weight 2 (rfft only gives half spectrum), except the last bin (Nyquist)
    w = np.full(inverse_cov.shape[1], 2.0)
    w[-1] = 1.0
    weighted_inverse_cov = inverse_cov * w[None, :, None, None]

    # N-1 real data points per channel (DC excluded), minus the fitted
    # parameters: the amplitude, plus the pulse position if it was searched.
    n_channels_per_group = np.array([len(group) for group in groups])
    n_fitted_parameters = 1 + np.asarray(fit_time_per_group)
    dof = n_channels_per_group * (n_samples - 1) - n_fitted_parameters
 
    sev_eval_pos = np.asarray(sev_eval_pos, dtype=np.int64)
 
    return partial(_chi2, sev=sev, sev_eval_pos=sev_eval_pos, grouped_channels=grouped_channels,
                   weighted_inverse_cov=weighted_inverse_cov, dof=dof)

class OFPulseHeight(ScalarFncBaseclass):
    """
    Calculate optimum filter pulse heights.

    For single channels, this merely filters event traces and performs a maximum search in a specified range of the record window (or evaluates the trace at a specific index). For multiple channels, however, the maximum search (or index evaluation) can be performed relative to other channels. If ``nps`` is supplied, the OF chi-squared is also computed.

    2D optimum filtering is also supported.
     
    :param of: The optimum filter(s) to use. One for each channel, i.e. has shape ``(N, M//2+1)`` where ``N`` is the number of channels and ``M`` is the record length. Using 2D filters is no exception here: The filters have to be supplied as shape ``(N, M//2+1)`` arrays.
    :type of: np.ndarray
    :param sev: The standard events corresponding to the filters. They are used as reference to calculate the filter (peak) RMS and (optionally) the chi-squared. One standard event per entry in ``of`` is needed. I.e. has to be of shape ``(N, M)``.
    :type sev: np.ndarray
    :param filter_groups: Only relevant if you intend to use 2D filtering. Here, you may specify which filters/channels should be filtered together (producing one output trace). Has to be a list of integers (specifying channels that should be filtered with the regular 1D filter) and tuples of integers (specifying channels that should be filtered together using the 2D filter). E.g. the argument ``[(0, 1), 2]`` would apply the 2D filter to channels 0 and 1 together, and the 1D filter to channel 2. You may only specify each channel exactly once. Defaults to None, i.e. all channels are treated independently and no 2D optimum filtering is applied.
    :type filter_groups: List[Union[int, Tuple[int]]], optional
    :param max_search: A list (one entry for each channel, or channel group in case you use a N-D filter) that specifies where to evaluate the filtered trace or where to look for maxima (potentially relative to another channel). If the entry is an integer ``k``, the filtered trace is evaluated at that integer ``k``. If the entry is a tuple of integers ``(a, b)``, the maximum is searched in the interval ``(a, b)``. If the entry is a tuple of floats ``(x, y)``, the maximum is searched in the interval ``(record_length*x, record_length*y)``, i.e. a float tuple specifies the search range relative to the record window. If the entry in ``relative_to`` of the respective channel is ``None``, the evaluation at ``k``, or search in ``(a, b)``/``(x, y)`` are absolute, i.e. relative to the full record window. If the entry in ``relative_to`` specifies another channel, the evaluation is done relative to the evaluation position of that channel. E.g. if channel 0 is evaluated at sample ``r`` (either because the user specified evaluation at ``r`` or because the maximum was found at ``r``) and channel 1's ``relative_to`` is channel 0 and its ``max_search`` is -10, then the filtered trace of channel 1 is evaluated 10 samples before the evaluation position of channel 0. Defaults to None, i.e. all evaluations are global. Defaults to ``(0.2, 0.4)``, i.e. searching between 20% and 40% of the record window for all channels.
    :type max_search: List[Union[int, float, Tuple[Union[int, float]]]], optional
    :param relative_to: Together with ``max_search``, you can specify relations between the filter evaluations of different channels. Has to be a list (one entry for each channel, or channel group in case you use a 2D filter). For ``None`` entries, the respective channel will have its maxima searched (or evaluated) **globally** (relative to the full record window) according to the respective entry in ``max_search``. If it is an integer ``c``, the evaluation is performed **relative to the evaluation index** of channel ``c``. This evaluation index can either result from a fixed evaluation position (specified in ``max_search``) or an actual maximum search. Defaults to ``None``, i.e. independent evaluation for all channels.
    :type relative_to: List[int], optional
    :param peak_rms_width: The number of samples before and after the filter evaluation sample that are used for calculating the filter RMS value. Defaults to 5 samples
    :type peak_rms_width: int, optional
    :param nps: The NPS/NCM(s) of the channel(s). One for each elements in ``filter_groups``. Each element has to be either a noise power spectrum of shape ``(M//2+1,)`` for a one-channel group, or a noise covariance matrix (NCM) of shape ``(R, R, M//2+1)`` for a R-channel group. default to None
    :type nps: List[Union[vai.NPS, vai.NCM]], optional
    
    :param kwargs: Additional keyword arguments for :class:`cait.versatile.OptimumFiltering` (or :class:`cait.versatile.OptimumFiltering2D`). Most notably, you can set ``method='linear'`` for a linear convolution of event traces larger than the one dictated by ``sev``.
    :type kwargs: Any

    :return: Tuple of calculated values. See ``vai.OFPulseHeight.names()`` and ``vai.OFPulseHeight.dtypes`` for what they are and which data types they have. Their description is given below.
    :rtype: Tuple[Union[float, int]]

    Output parameters are:

    - **of_ph** (V): The 'optimum filter pulse height'. Either evaluated at a fixed sample or through the maximum search in a specified interval (see arguments ``max_search`` and ``relative_to``). Note that this is not necessarily the global maximum of the filtered event.
    - **of_max_val** (V): The global maximum of the filtered event.
    - **of_eval_pos** (samples): The position (index) where the filtered event was evaluated (the value of the filtered event at this index is **of_ph**).
    - **of_max_pos** (samples): The position (index) of the global maximum of the filtered event (the value of the filtered event at this index is **of_max_val**).
    - **of_rms** (V): The root mean square (RMS) value between the filtered event and the filtered reference SEV. The reference is obtained by scaling the SEV to **of_ph** and shifting it relative to the event such that their **of_eval_pos** indices are aligned. This RMS value is global (all samples which were not invalidated because of the shifting).
    - **of_peak_rms** (V): Same as **of_rms** but only the number of samples specified by argument ``peak_rms_width`` before and after the **of_eval_pos** is used for the calculation.
    - **of_chi2** (V): The chi-squared value of the event. If ``nps`` is None, it is set to -404 for all events.
    - **of_chi2_red** (V): The reduced chi-squared value of the event. If ``nps`` is None, it is set to -404 for all events.

    .. warning::
        If you directly use this function, make sure to retrieve its results by first applying it to an iterator ``of_res = vai.apply(f, it)`` and unpacking it into a dictionary ``of_res_dict = {k: v for k, v in zip(f.names(), of_res)}`` (as explained in the example below). By doing so, you future-proof your code as more outputs might be added to the function in the future.

    **Example:**

    .. code-block:: python

        import cait.versatile as vai

        record_length = 2**14

        # Generate mock data (two channels)
        md = vai.MockData(record_length=record_length)
        it = md.get_event_iterator()
        sev, of = md.sev, md.of

        # Filtering single channel
        f1 = vai.OFPulseHeight(
            of=of[0],
            sev=sev[0],
        )

        # See what the function is doing
        vai.Preview(it[0], f1)

        # Apply function to all events (this returns a tuple of arrays).
        of_res = vai.apply(f1, it[0])

        # Generate a directory where the keys correspond to the names
        # of the function outputs and the values to the calculated values.
        # Always (!) access them like this as the number of output values
        # might increase in the future. By accessing them like this, you make
        # sure that your code doesn't break.
        of_res_dict = {k: v for k, v in zip(f1.names(), of_res)}

    .. image:: media/OFPulseHeight_preview1.png

    .. code-block:: python

        # Filtering two channels and perform a maximum search for
        # the second one in an interval [-300, -100] samples relative
        # to the maximum found for the first channel.
        f2 = vai.OFPulseHeight(
            of=of,
            sev=sev,
            relative_to=[None, 0], 
            max_search=[(0.2, 0.4), (-300, -100)],
        )

        vai.Preview(it, f2)

    .. image:: media/OFPulseHeight_preview2.png

    .. code-block:: python

        # Generate mock stream data with three channels
        s = vai.MockStream(
            rate_Hz=1, 
            seed=137,
            pulse_shape=[[0.5, 0.5, 0.3, 0.1, 10.0], [0.3, 0.5, 0.3, 0.01, 4.0], [0.3, 0.5, 0.3, 0.01, 4.0]],
            tp_shape=[[0.5, 0.5, 0.3, 0.01, 20.0], [0.5, 0.5, 0.3, 0.01, 10.0], [0.5, 0.5, 0.3, 0.01, 10.0]],
            baseline_sig=[0.005, 0.001, 0.002],
        )
        it = s.get_event_iterator(
            ["Ch0", "Ch1", "Ch2"], 
            record_length=record_length, 
            inds=[(4+x)*record_length for x in range(10)],
        )

        # Filter two of the three channels with larger stream window
        # (potentially reduces filter edge effects)
        f3 = vai.OFPulseHeight(
            of=of,
            sev=sev,
            method="linear",
        )

        vai.Preview(it[:2].with_extended_window(), f3)

    .. image:: media/OFPulseHeight_preview3.png

    .. code-block:: python

        # Filter first two channels with 2D filter and read third one
        # relative to the evaluation position of the 2D filtered trace, while also computing the chi-squared
        # Note that here, we just use the filter/sev of the second channel 
        # twice. This is just for this demonstration (you would have 
        # three different filters/templates of course).
        f4 = vai.OFPulseHeight(
            of=[of[0], of[1], of[1]],
            sev=[sev[0], sev[1], sev[1]],
            filter_groups=[(0, 1), 2],    # 0 and 1 together, 2 separately
            relative_to=[None, 0],        # (0, 1) absolute, 2 relative to (0, 1)
            max_search=[(0., 1.), -1200], # maximum search in entire window for (0, 1),
                                          # fixed evaluation of 2 (1200 samples before
                                          # maximum of (0, 1)).
            nps=[ncm_ch0_ch1, nps_ch2]    # vai.NCM for (0, 1), vai.NPS for 2
        )

        vai.Preview(it, f4)

    .. image:: media/OFPulseHeight_preview4.png
    """
    _outputs = (
        ("of_ph", float),
        ("of_max_val", float),
        ("of_eval_pos", int),
        ("of_max_pos", int),
        ("of_rms", float),
        ("of_peak_rms", float),
        ("of_chi2", float),
        ("of_chi2_red", float),
    )

    def __init__(
        self, 
        of: np.ndarray, 
        sev: np.ndarray,
        *,
        filter_groups: List[Union[int, Tuple[int]]] = None,
        max_search: List[Union[int, float, Tuple[Union[int, float]]]] = (0.2, 0.4),
        relative_to: List[int] = None, 
        peak_rms_width: int = 5,
        nps: List[Union["NPS", "NCM"]] = None,
        **kwargs,
    ):
        # Sanitize input arrays
        of = np.atleast_2d(of)
        sev = np.atleast_2d(sev)
        self._record_length = sev.shape[-1]
        self._n_channels = sev.shape[0]
        self._calc_chi2 = nps is not None
        
        # Check if shapes of OF and SEV are compatible.
        if not of.shape[0] == sev.shape[0]:
            raise ValueError(f"OF and SEV have to have the same number of channels. Got {of.shape[0]} and {sev.shape[0]}.")
        if of.shape[-1] != sev.shape[-1]//2 + 1:
            raise ValueError(f"Input argument 'of' has to have shape (N, M//2+1) for input argument 'sev' of shape (N, M).")
        
        # If filter_groups is None, all channels are treated normally (no 2D OF treatment)
        if filter_groups is None:
            filter_groups = list(range(self._n_channels))

        if not all(isinstance(x, (int, tuple)) for x in filter_groups):
            raise ValueError(f"Input argument 'filter_groups' has to be a list of ints or tuple of ints. Got {[type(x) for x in filter_groups]}")
        for x in filter_groups:
            if isinstance(x, tuple):
                if not all(isinstance(i, int) for i in x):
                    raise ValueError(f"Input argument 'filter_groups' has to be a list of ints or tuple of ints. Got {[type(i) for i in x]}")
        # Flatten list of ints and tuples of ints and check if all ints are valid channel indices.
        fgroups_flattend = [x for y in filter_groups for x in (y if isinstance(y, tuple) else (y,))]
        if len(fgroups_flattend) > self._n_channels:
            raise ValueError(f"You specified more channels in 'filter_groups' ({len(fgroups_flattend)}) than there are available channels in 'of' and 'sev' ({self._n_channels}).")
        if len(fgroups_flattend) < self._n_channels:
            raise ValueError(f"You specified less channels in 'filter_groups' ({len(fgroups_flattend)}) than there are available channels in 'of' and 'sev' ({self._n_channels}).")
        for i in fgroups_flattend:
            if i < 0 or i >= self._n_channels:
                raise ValueError(f"Values in 'filter_groups' have to specify valid channel indices. Got index {i} but number of channels is {self._n_channels}.")

        self._filter_groups = filter_groups
        self._n_filters = len(filter_groups)

        if self._calc_chi2:
            if str(kwargs.get("method", "")).lower() == "linear_pad":
                raise NotImplementedError("Chi-squared calculation is not implemented for `method='linear_pad'`.")
            if len(nps) != self._n_filters:
                raise ValueError(
                    "There must be one NPS/NCM per filter group. "
                    f"Got {len(nps)} 'nps' elements and "
                    f"{self._n_filters} filter groups."
                )
            for n in nps:
                if not isinstance(n, (vai.NPS, vai.NCM)):
                    raise TypeError("Each element of ``nps`` must be a NPS or NCM object!")

        # If max_search and relative_to aren't given as lists, the input is used for all channels.
        if not isinstance(max_search, list):
            max_search = [max_search]*self._n_filters
        if not isinstance(relative_to, list):
            relative_to = [relative_to]*self._n_filters
        
        # Check if exactly one element in max_search and relative_to is given for each channel
        if not len(max_search) == self._n_filters:
            raise ValueError(f"If 'max_search' is a list, it has to have length==n_channels (counting 2d-OF groups as single channel). Got {len(max_search)} and {self._n_filters}.")
        if not len(relative_to) == self._n_filters:
            raise ValueError(f"If 'relative_to' is a list, it has to have length==n_channels (counting 2d-OF groups as single channel). Got {len(relative_to)} and {self._n_filters}.")
        
        # Make sure that at least one entry in relative_to is None,
        # meaning that at least one of the evaluations is absolute.
        # (If all evaluations are relative to each other, we cannot
        # resolve it).
        if relative_to.count(None) == 0:
            raise ValueError(f"At least one entry in 'relative_to' has to be None. Got {relative_to}.")
        
        # Check if relative channels can be resolved (i.e. second 
        # channel can only be relative to first, third can only be
        # relative to first or second, etc.
        for i, rt in enumerate(relative_to):
            if rt is None:
                continue 

            # Self-reference
            if rt == i:
                raise ValueError(f"Self-reference for channel {rt}.")
                
            if rt >= self._n_filters:
                raise ValueError(f"Relative channel reference '{rt}' is invalid. Only {self._n_filters} channels (or 2d-OF groups of channels) are available.")
                
            if not isinstance(rt, int):
                raise ValueError(f"All entries in 'relative_to' have to be None or integers. Got {type(rt)}.")
            
            s = rt
            for j in range(self._n_filters):
                s = relative_to[s]
                if s is None:
                    break
                    
            if j == len(relative_to):
                raise ValueError(f"Relative channels cannot be resolved for relative_to={relative_to}.")
                
        # Sanitize relative_to for use with numba.
        relative_to_sanitized = np.zeros(len(relative_to), dtype=np.int32)
        for i, rt in enumerate(relative_to):
            if rt is None:
                relative_to_sanitized[i] = -1
            else:
                relative_to_sanitized[i] = rt
        
        # Make sure that the search intervals are all given as (tuples of) integers.
        # Also sanitize for use with numba.
        where = np.zeros((len(max_search), 2), dtype=np.int32)
        for i, ms in enumerate(max_search):
            if isinstance(ms, int):
                where[i, :] = np.array([ms, ms], dtype=np.int32)
            elif isinstance(ms, float):
                where[i, :] = np.array([int(ms*self._record_length), int(ms*self._record_length)], dtype=np.int32)
            elif isinstance(ms, tuple):
                if len(ms) != 2:
                    raise ValueError(f"For tuple entries in 'max_search', the tuple has to have length 2. Got {len(ms)}.")
                temp_list = []
                for val in ms:
                    if isinstance(val, int):
                        temp_list.append(val)
                    elif isinstance(val, float):
                        temp_list.append(int(val*self._record_length))
                    else:
                        raise ValueError(f"For tuple entries in 'max_search', the tuple entries must be integer or floats. Got {type(val)}.")
                
                where[i, :] = np.array(temp_list, dtype=np.int32)
            else:
                raise ValueError(f"All entries in 'max_search' have to be integers, floats, or tuples. Got {type(ms)}.")
        
        # The SEV has fixed length, i.e. we cannot use method="linear" for filtering it.
        # We therefore define a dummy function which does nothing UNLESS the method is 'linear',
        # in which case we pad the SEV before it's filtered.
        if "method" in kwargs and kwargs["method"].lower() == "linear":
            def outer(f):
                def inner(x):
                    k = np.ndim(x) - 1
                    return f(
                        np.pad(x, (*([(0, 0)]*k), (self._record_length, self._record_length)))
                    )
                return inner
        else:
            def outer(f):
                def inner(x): 
                    return f(x)
                return inner

        handle_method = outer

        # Regular case (1D-OF only)
        if self._n_channels == self._n_filters:
            self._filter = OptimumFiltering(of, **kwargs)
            sev_filter = handle_method(OptimumFiltering(of, **kwargs))
        # 2D-OF case
        else:
            of_list = [
                (
                    OptimumFiltering(of[fg], **kwargs) 
                    if isinstance(fg, int) 
                    else OptimumFiltering2D(of[..., list(fg), :], **kwargs)
                )
                for fg in filter_groups
            ]
            of_list_sev = [
                (
                    handle_method(OptimumFiltering(of[fg], **kwargs) )
                    if isinstance(fg, int) 
                    else handle_method(OptimumFiltering2D(of[..., list(fg), :], **kwargs))
                )
                for fg in filter_groups
            ]
            
            self._filter = lambda ev: _mixed_of_helper(ev, of_list, filter_groups)
            sev_filter = lambda ev: _mixed_of_helper(ev, of_list_sev, filter_groups)
                
        self._search = lambda event: _max_search(event, where, relative_to_sanitized)
        
        sev_filtered = np.atleast_2d(sev_filter(np.atleast_2d(sev)))
        _, sev_eval_pos, *_ = self._search(sev_filtered)
        
        self._rms = lambda event, phs, eval_pos: _rms(event, eval_pos, sev_filtered, phs, sev_eval_pos, peak_rms_width)
        
        if self._calc_chi2:
            # Array with 1 if the time was fitted, 0 if the evaluation occurred at fixed position
            fit_time_per_group = np.asarray(
                where[:, 0] != where[:, 1],
                dtype=np.int64,
            )
            self._chi2 = _make_residual_chi2(
                sev, sev_eval_pos, nps, filter_groups, fit_time_per_group
            )
    
    def __call__(self, event):
        if self._n_channels == 1:
            if event.ndim > 1:
                # (n_events, record_length) -> (n_events, 1, record_length)
                event = np.transpose(np.atleast_3d(event), [0, 2, 1])
            else:
                # (record_length, ) -> (1, record_length)
                event = np.atleast_2d(event)
        
        self._filtered_event = np.atleast_2d(self._filter(event))
        max_pos, eval_pos, max_ph, eval_ph, self._actual_where = self._search(self._filtered_event)
        rms, peak_rms = self._rms(self._filtered_event, eval_ph, eval_pos)

        # Compute chi-squared if nps is passed, otherwise return arrays filled with -404
        if self._calc_chi2:
            chi2, chi2_red = self._chi2(
                event,
                eval_ph,
                eval_pos,
            )
        else:
            chi2 = np.full(eval_ph.shape, -404.0, dtype=float)
            chi2_red = np.full(eval_ph.shape, -404.0, dtype=float)

        return (
            eval_ph,
            max_ph,
            eval_pos,
            max_pos,
            rms,
            peak_rms,
            chi2,
            chi2_red
        )

    @property
    def batch_support(self):
        return "full"
    
    def preview(self, event):
        out_dict = {k: v for k, v in zip(self.names(), self(event))}
        ev_filtered = self._filtered_event.squeeze()
        event_x = np.arange(event.shape[-1])
        filtered_x = np.arange(event.shape[-1])

        # If method="linear" was used, the filtered trace and 
        # initial trace have different lengths.
        if ev_filtered.shape[-1] != event.shape[-1]:
            event_x = event_x - self._record_length
            filtered_x = event_x[self._record_length: -self._record_length]

        aw = self._actual_where.squeeze()
        ev = RemoveBaseline()(event)
        lb = min(np.min(ev), np.min(ev_filtered))
        ub = max(np.max(ev), np.max(ev_filtered))
        
        if np.ndim(event) > 1:
            d, s = dict(), dict()
            for i in range(self._n_channels):
                d[f"Ch{i}"] = [event_x, ev[i]]
            if self._n_filters == 1:
                d[f"filtered event"] = [filtered_x, ev_filtered]
                s[f"eval_pos"] = [[out_dict["of_eval_pos"]], [out_dict["of_ph"]]]
                s[f"max_pos"] = [[out_dict["of_max_pos"]], [out_dict["of_max_val"]]]
                d[f"Search"] = [[aw[0], aw[0], aw[1], aw[1], aw[0]], [lb, ub, ub, lb, lb]]
            else:
                for i in range(self._n_filters):
                    d[f"filtered Ch{i}"] = [filtered_x, ev_filtered[i]]
                    s[f"eval_pos Ch{i}"] = [[out_dict["of_eval_pos"][i]], [out_dict["of_ph"][i]]]
                    s[f"max_pos Ch{i}"] = [[out_dict["of_max_pos"][i]], [out_dict["of_max_val"][i]]]
                    d[f"Search Ch{i}"] = [[aw[i][0], aw[i][0], aw[i][1], aw[i][1], aw[i][0]], [lb, ub, ub, lb, lb]]
        else:
            d = {
                "event": [event_x, ev], 
                "filtered event": [filtered_x, ev_filtered],
                "Search": [[aw[0], aw[0], aw[1], aw[1], aw[0]], [lb, ub, ub, lb, lb]]
            }
            s = {
                "eval_pos": [np.atleast_1d(out_dict["of_eval_pos"]), np.atleast_1d(out_dict["of_ph"])],
                "max_pos": [np.atleast_1d(out_dict["of_max_pos"]), np.atleast_1d(out_dict["of_max_val"])],
            }
        
        fmt_arr = lambda l: ", ".join([f"{x:.2g}" for x in np.atleast_1d(l)])
        
        label = (
            f"ph=[{fmt_arr(out_dict['of_ph'])}] V, "
            f"rms=[{fmt_arr(out_dict['of_rms'])}] V, "
            f"peak_rms=[{fmt_arr(out_dict['of_peak_rms'])}] V"
        )

        if self._calc_chi2:
            label += (
                f", chi2=[{fmt_arr(out_dict['of_chi2'])}]"
                f", chi2_red=[{fmt_arr(out_dict['of_chi2_red'])}]"
            )

        return dict(line=d, scatter=s, axes=dict(xaxis=dict(label=label)))